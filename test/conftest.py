"""Pytest configuration: record the BLAS thread pools in the benchmarks.

The time of the benchmarks that call BLAS/LAPACK depends on the number of
threads of every BLAS library loaded in the process. A process can hold
several of them (the wheels of ``numpy`` and ``scipy`` ship each its own
OpenBLAS) and their thread pools add up: when the total exceeds the number of
available CPUs, calls that are short and frequent (DMRG, small dense
matrices) can get two orders of magnitude slower.

For every test that uses the ``benchmark`` fixture, the information about the
pools is stored in ``benchmark.extra_info["blas"]`` (it ends up in the JSON of
``--benchmark-save``), and a warning is emitted, once, if the configuration is
suspicious (more threads than CPUs, a pool that uses the SMT siblings of the
physical cores, or several BLAS libraries). Requires ``threadpoolctl`` (included in the ``bench`` extra) to
see the pools; otherwise only the environment variables are recorded.

The size of the chain of ``test.helper`` (``CHAIN_SIZE``) is stored in
``benchmark.extra_info["chain_size"]``: the times of two runs with different
sizes cannot be compared, and ``tools/compare_benchmarks.py`` checks it. It is
``None`` for the benchmarks that do not use ``test.helper``.

``benchmark.extra_info["profiled"]`` tells if the run was under the profiler
(``--profile``), which multiplies the times by 2.5 to 3 in the cases of pure
Python: the results of profiled and not profiled runs cannot be compared.
"""

import os
import sys
import warnings
from test.benchmark_utils import BENCHMARKS
from test.dashboard_benchmarks import DASHBOARD, NODE_IDS

import h5py
import numpy
import pytest
import qutip
import scipy

THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)

_WARNED = False


def available_cpus() -> int:
    """Return the number of CPUs this process is allowed to run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover  (macOS, Windows)
        return os.cpu_count() or 1


def parse_physical_cores(cpuinfo: str, allowed=None):
    """Count the physical cores in the text of ``/proc/cpuinfo``.

    Parameters
    ----------
    cpuinfo : str
        Content of ``/proc/cpuinfo``.
    allowed : collection of int, optional
        Logical CPUs to consider (the affinity of the process). By default,
        all of them.

    Returns
    -------
    int or None
        Number of distinct ``(physical id, core id)`` pairs among the logical
        CPUs, or ``None`` if the text does not have that information (some
        virtual machines and ARM systems).
    """
    cores = set()
    for block in cpuinfo.split("\n\n"):
        fields = {}
        for line in block.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                fields[key.strip()] = value.strip()
        if not {"processor", "core id"} <= fields.keys():
            continue
        if allowed is not None and int(fields["processor"]) not in allowed:
            continue
        cores.add((fields.get("physical id", "0"), fields["core id"]))
    return len(cores) or None


def physical_cores():
    """Return the physical cores available to this process, or ``None``.

    Only on Linux. A logical CPU that shares its core with another one (SMT,
    hyper-threading) counts for the core, not for a new one.
    """
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            text = cpuinfo.read()
        allowed = os.sched_getaffinity(0)
    except (OSError, AttributeError):
        return None
    return parse_physical_cores(text, allowed)


def blas_info() -> dict:
    """Describe the BLAS thread pools of the process.

    Returns
    -------
    dict
        ``env`` (thread environment variables), ``cpus`` (available CPUs),
        ``pools`` (one entry per BLAS library: ``filepath``, ``prefix``,
        ``internal_api``, ``num_threads``) or ``None`` if ``threadpoolctl``
        is not installed, ``total_threads`` (sum over the pools),
        ``concurrent_threads`` (threads that can be busy or spinning at the
        same time: the calling thread, shared by all the libraries, plus the
        workers of every pool), ``oversubscribed``
        (``concurrent_threads > cpus``), ``physical_cores`` (``None`` if it
        is not known) and ``uses_smt`` (some pool has more threads than
        physical cores).
    """
    info = {
        "env": {name: os.environ.get(name) for name in THREAD_ENV_VARS},
        "cpus": available_cpus(),
        "pools": None,
        "total_threads": None,
        "concurrent_threads": None,
        "oversubscribed": None,
        "physical_cores": physical_cores(),
        "uses_smt": None,
    }
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return info
    pools = [
        {
            "filepath": pool.get("filepath"),
            "prefix": pool.get("prefix"),
            "internal_api": pool.get("internal_api"),
            "num_threads": pool.get("num_threads"),
        }
        for pool in threadpool_info()
        if pool.get("user_api") == "blas"
    ]
    info["pools"] = pools
    counts = [pool["num_threads"] or 1 for pool in pools]
    info["total_threads"] = sum(counts)
    # a pool of n threads has n - 1 workers, the n-th is the calling thread
    info["concurrent_threads"] = 1 + sum(count - 1 for count in counts)
    info["oversubscribed"] = info["concurrent_threads"] > info["cpus"]
    if info["physical_cores"] is not None:
        info["uses_smt"] = max(counts, default=0) > info["physical_cores"]
    return info


def _warnings_for(info: dict) -> list:
    """Return the messages about the configuration of the thread pools."""
    pools = info["pools"]
    if pools is None:
        return [
            "threadpoolctl is not installed: the BLAS thread pools are not "
            "recorded in the benchmarks, and the thread configuration is not "
            "checked (`pip install threadpoolctl`, or the `bench` extra)."
        ]
    if not pools:
        return []
    messages = []
    if info["oversubscribed"]:
        detail = ", ".join(f"{p['prefix']}: {p['num_threads']}" for p in pools)
        messages.append(
            f"the BLAS thread pools ({detail}) add up to "
            f"{info['concurrent_threads']} concurrent threads on "
            f"{info['cpus']} available CPUs. Short and frequent "
            "BLAS calls can be orders of magnitude slower. Set "
            "OPENBLAS_NUM_THREADS (e.g. `make benchmark-dense THREADS=n`) so "
            "that the total does not exceed the CPUs."
        )
    if info["uses_smt"]:
        messages.append(
            f"a BLAS pool has more threads than the {info['physical_cores']} "
            "physical cores available (it uses the SMT siblings). The large "
            "dense operations do not gain from them, and the short and "
            "frequent calls (DMRG, RPA, projections) can be slower than with "
            "one thread per core: it depends on the machine and the "
            "library. Compare with `make benchmark-dense "
            f"THREADS={info['physical_cores']}`."
        )
    libraries = {pool["filepath"] for pool in pools}
    if len(libraries) > 1:
        messages.append(
            f"{len(libraries)} different BLAS libraries are loaded "
            "(typical of numpy and scipy installed from pip wheels, or mixed "
            "with conda packages); their thread pools add up. Installing "
            "numpy and scipy from the same source makes them share one."
        )
    return messages


@pytest.fixture(autouse=True)
def _record_library_info(request):
    """Store the BLAS thread pools in the benchmarks (and warn, once)."""
    global _WARNED  # pylint: disable=global-statement
    if "benchmark" not in request.fixturenames:
        yield
        return
    info = blas_info()
    versions = {
        name: module.__version__
        for name, module in (
            ("numpy", numpy),
            ("scipy", scipy),
            ("qutip", qutip),
            ("h5py", h5py),
        )
    }
    benchmark = request.getfixturevalue("benchmark")
    benchmark.extra_info["blas"] = info
    benchmark.extra_info["backend versions"] = versions
    benchmark.extra_info["chain_size"] = getattr(
        sys.modules.get("test.helper"), "CHAIN_SIZE", None
    )
    option = request.config.option
    benchmark.extra_info["profiled"] = bool(
        getattr(option, "profile", False) or getattr(option, "profile_svg", False)
    )
    if not _WARNED:
        _WARNED = True
        for message in _warnings_for(info):
            warnings.warn(message, RuntimeWarning, stacklevel=1)
    yield


def _mark_dashboard(items):
    """Mark with ``dashboard`` the benchmarks listed in ``dashboard_benchmarks``.

    Warns about the entries of the modules that were collected that match no
    test (only if the benchmarks are enabled: otherwise their cases do not
    exist).
    """
    wanted = set(NODE_IDS)
    found = set()
    for item in items:
        if item.nodeid in wanted:
            item.add_marker(pytest.mark.dashboard)
            found.add(item.nodeid)
    if not BENCHMARKS:
        return
    collected = {item.nodeid.split("::")[0] for item in items}
    for (module, _, _), node in zip(DASHBOARD, NODE_IDS):
        if module in collected and node not in found:
            warnings.warn(
                f"The benchmark of the dashboard {node} does not exist.",
                RuntimeWarning,
                stacklevel=1,
            )


def pytest_collection_modifyitems(config, items):  # pylint: disable=unused-argument
    """Mark the benchmarks of the dashboard, and skip the timing benchmarks
    unless ``BENCHMARKS`` is set.

    The tests that use the ``benchmark`` fixture, or are marked with
    ``benchmark``, are skipped before their fixtures are set up, so this works
    also if ``pytest-benchmark`` is not installed.
    """
    _mark_dashboard(items)
    if BENCHMARKS:
        return
    skip = pytest.mark.skip(reason="run only in benchmarks (set BENCHMARKS=1)")
    for item in items:
        if "benchmark" in getattr(item, "fixturenames", ()) or item.get_closest_marker(
            "benchmark"
        ):
            item.add_marker(skip)
