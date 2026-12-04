"""Tests of the diagnostics of the BLAS thread pools of ``test/conftest.py``."""

from importlib import util as importlib_util
from test import conftest
from unittest import mock

import pytest

THREAD_POOL_CTL_AVAILABLE = importlib_util.find_spec("threadpoolctl") is not None


def _cpuinfo(logical, per_core=2, physical_ids=1):
    """Text of ``/proc/cpuinfo`` with ``per_core`` logical CPUs per core."""
    per_package = logical // physical_ids
    blocks = []
    for cpu in range(logical):
        package, local = divmod(cpu, per_package)
        blocks.append(
            f"processor\t: {cpu}\nphysical id\t: {package}\n"
            f"core id\t\t: {local // per_core}\ncpu cores\t: {per_package // per_core}\n"
        )
    return "\n\n".join(blocks) + "\n\n"


@pytest.mark.parametrize(
    ("logical", "per_core", "packages", "expected"),
    [(12, 2, 1, 6), (8, 2, 1, 4), (4, 1, 1, 4), (16, 2, 2, 8)],
)
def test_parse_physical_cores(logical, per_core, packages, expected):
    """Logical CPUs that share a core count once; cores of different packages
    with the same ``core id`` count apart."""
    text = _cpuinfo(logical, per_core, packages)
    assert conftest.parse_physical_cores(text) == expected


def test_parse_physical_cores_respects_the_affinity():
    """Only the allowed logical CPUs are considered."""
    text = _cpuinfo(12)
    assert conftest.parse_physical_cores(text, {0, 1}) == 1  # SMT siblings
    assert conftest.parse_physical_cores(text, {0, 2}) == 2


def test_parse_physical_cores_without_topology():
    """Without ``core id`` the number is unknown."""
    assert conftest.parse_physical_cores("processor\t: 0\nmodel name\t: x\n\n") is None
    assert conftest.parse_physical_cores("") is None


def _info(threads, cpus, cores):
    """``blas_info()`` with simulated pools of one library."""
    pools = [
        {
            "user_api": "blas",
            "filepath": "/lib/libopenblas.so",
            "prefix": "libopenblas",
            "internal_api": "openblas",
            "num_threads": count,
        }
        for count in threads
    ]
    with (
        mock.patch("threadpoolctl.threadpool_info", return_value=pools),
        mock.patch.object(conftest, "available_cpus", return_value=cpus),
        mock.patch.object(conftest, "physical_cores", return_value=cores),
    ):
        return conftest.blas_info()


@pytest.mark.skipif(
    THREAD_POOL_CTL_AVAILABLE is False, reason="threadpoolctl not available."
)
@pytest.mark.parametrize(
    ("threads", "cpus", "cores", "smt", "messages"),
    [
        ([4], 8, 4, False, 0),  # one thread per physical core
        ([5], 8, 4, True, 1),  # one sibling of SMT
        ([12], 12, 6, True, 1),
        ([4], 4, 4, False, 0),  # no SMT
        ([8], 8, None, None, 0),  # unknown topology: nothing to say
    ],
)
def test_smt_warning(threads, cpus, cores, smt, messages):
    """The warning appears when a pool has more threads than physical cores."""
    info = _info(threads, cpus, cores)
    assert info["uses_smt"] is smt
    assert info["oversubscribed"] is False
    assert len(conftest._warnings_for(info)) == messages  # pylint: disable=W0212


@pytest.mark.skipif(
    THREAD_POOL_CTL_AVAILABLE is False, reason="threadpoolctl not available."
)
def test_oversubscription_counts_the_calling_thread_once():
    """Two pools of ``n`` threads run ``2n - 1`` threads at the same time."""
    info = _info([8, 8], 8, 4)
    assert info["concurrent_threads"] == 15
    assert info["oversubscribed"] is True
    assert _info([4, 4], 8, 4)["oversubscribed"] is False
