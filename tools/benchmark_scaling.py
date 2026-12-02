#!/usr/bin/env python
"""Check how the cost of the cases of a benchmark module grows with CHAIN_SIZE.

The benchmarks of ``make benchmark-<set>`` run with a chain of
``BENCHMARK_CHAIN_SIZE`` sites (20 by default). A case whose cost grows
exponentially with the number of sites (for instance, an operator that is a
dense block over the whole chain) may need hours or all the memory with 20
sites, and it only shows when the full benchmark is run. This tool runs every
case once (``--benchmark-disable``) with several small sizes, with a limit of
time and of memory, and reports the cases that

* fail at some size,
* do not finish at a size, while they had been running for much longer than
  they took at the previous one (a run that is just long is not blamed on the
  test that happened to be running: use ``--timeout``), or
* are projected to take more than ``--max-call-time`` seconds (60 by default)
  for a single call with ``--target-size`` sites (20 by default).

The projection supposes that the growth of the last steps continues: it is the
growth per site between the sizes at which the case finished (the smaller of the
last two steps, so that one noisy measurement does not decide), repeated up to
the target size. It is generous with an exponential and pessimistic with a
polynomial, because the growth per site of a polynomial decreases. It does not
depend on the degree of the growth: an input with N**4 terms grows with the
fourth power or more, and that is fine as long as the target is reachable.

The tool also prints the projected total time at the target size, adding a few
calls per case (an unmeasured one and the rounds of ``run_benchmark``). It
counts only the calls of the cases, without profiling: the ``make
benchmark-<set>`` targets also import the modules (with 20 sites, from 15 seconds
to more than a minute) and run under the profiler, which multiplied by 2.5 to 3
the time of the quadratic form cases of the operators benchmarks, so a real run
takes longer. The total depends on the machine.

Use it for every new benchmark module, for instance::

    python tools/benchmark_scaling.py test/basic_operators/test_operator_methods_benchmarks.py

Each test is compared with itself at the sizes where it finished, so a test that
does not finish at the largest sizes is still analyzed. The set of cases of some
modules depends on the size (``test_expect_benchmarks.py`` includes the exact
Gibbs states of up to 8 sites): use sizes of 10 or more for them
(``--sizes 10 12 14``).

The exit status is 0 if no case is reported, 1 if there are cases to review, and 3
if there is not enough data to compare (no case finished, or only one size).
"""

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))


def run_size(files, size, timeout, memory_gb, pytest_args):
    """Run the cases once with ``CHAIN_SIZE=size``.

    Returns ``(times, failed, status, stuck, elapsed)``: the duration of each
    test that finished, the tests that failed, ``"ok"``, ``"timeout"`` or the
    exit status of the run, the test that was running when the run was
    interrupted, and for how many seconds it had been running.
    """
    with tempfile.NamedTemporaryFile("r", suffix=".jsonl") as log:
        env = dict(
            os.environ,
            BENCHMARKS="1",
            QALMA_ALLTESTS="1",
            CHAIN_SIZE=str(size),
            BENCHMARK_SCALING_LOG=log.name,
            PYTHONPATH=os.pathsep.join(
                [TOOLS, os.environ.get("PYTHONPATH", "")]
            ).rstrip(os.pathsep),
        )
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "benchmark_scaling_plugin",
            "--benchmark-disable",
            *pytest_args,
            *files,
        ]
        limit = int(memory_gb * 2**30)

        def set_limits():
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

        try:
            result = subprocess.run(
                command,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=set_limits,
                check=False,
            )
            status = (
                "ok" if result.returncode in (0, 1) else f"exit {result.returncode}"
            )
        except subprocess.TimeoutExpired:
            status = "timeout"
        stopped = time.time()
        records = [json.loads(line) for line in log if line.strip()]

    times, failed, started, started_at, finished = {}, set(), None, None, set()
    for record in records:
        if record["event"] == "start":
            started, started_at = record["nodeid"], record["time"]
        elif record["when"] == "call":
            times[record["nodeid"]] = record["duration"]
            finished.add(record["nodeid"])
        if record["event"] == "done" and record["outcome"] == "failed":
            failed.add(record["nodeid"])
    if status != "ok" and started is not None and started not in finished:
        return times, failed, status, started, stopped - started_at
    return times, failed, status, None, 0.0


def project_cost(series, target_size):
    """Project the time of a call to ``target_size``, supposing that the growth continues.

    ``series`` maps sizes to times (seconds). The growth per site of the last
    steps is repeated from the largest size up to ``target_size``: the smaller
    of the growths of the last two steps, so that one noisy measurement does not
    decide (an exponential grows in both). Times below 1 ms are taken as 1 ms,
    because their ratios are noise. Returns ``None`` with fewer than two sizes.
    """
    sizes = sorted(series)
    if len(sizes) < 2:
        return None
    tail = sizes[-3:]
    growths = []
    for small, large in zip(tail[:-1], tail[1:]):
        t_small, t_large = max(series[small], 1.0e-3), max(series[large], 1.0e-3)
        growths.append((t_large / t_small) ** (1.0 / (large - small)))
    last = max(series[sizes[-1]], 1.0e-3)
    return last * min(growths) ** max(0, target_size - sizes[-1])


def is_culprit(elapsed, previous):
    """Tell if a test that was running when the time ran out is to blame.

    It is if it had been running for much longer than it took at the previous
    size (more than 5 times, and more than 10 seconds), or for more than 30
    seconds if it was not run at the previous size.
    """
    if previous is None:
        return elapsed > 30.0
    return elapsed > max(10.0, 5.0 * previous)


def calls_per_case(seconds):
    """The calls that ``run_benchmark`` makes with a case of a given duration."""
    return 1 + max(3, min(30, math.ceil(0.02 / max(seconds, 1.0e-9))))


def parse_sizes(text):
    """The sizes of a comma separated string, ``"10,12,14"``."""
    return [int(item) for item in text.split(",") if item]


def join_sizes(argv):
    """Make ``--sizes 10 12 14 file.py`` work.

    ``argparse`` would take ``file.py`` as one more size. The integers that
    follow ``--sizes`` are joined in a single, comma separated, argument.
    """
    result, position = [], 0
    while position < len(argv):
        result.append(argv[position])
        position += 1
        if result[-1] == "--sizes":
            sizes = []
            while position < len(argv) and argv[position].isdigit():
                sizes.append(argv[position])
                position += 1
            result.append(",".join(sizes))
    return result


def main(argv=None):
    """Entry point. Returns the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", help="benchmark modules")
    parser.add_argument(
        "--sizes",
        type=parse_sizes,
        default=[6, 8, 10, 12, 14],
        help="values of CHAIN_SIZE, separated by spaces or commas (default 6 8 10 12 14)",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=20,
        help="size to which the cost is projected (default 20, as make benchmark)",
    )
    parser.add_argument(
        "--max-call-time",
        type=float,
        default=60.0,
        help="seconds of a call at the target size that are accepted (default 60)",
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0, help="seconds per size (default 600)"
    )
    parser.add_argument(
        "--memory-gb", type=float, default=4.0, help="memory limit (default 4 GB)"
    )
    argv = sys.argv[1:] if argv is None else argv
    args, pytest_args = parser.parse_known_args(join_sizes(argv))
    if not args.sizes:
        parser.error("--sizes needs at least one integer")

    results, notes = {}, []
    for size in args.sizes:
        times, failed, status, stuck, elapsed = run_size(
            args.files, size, args.timeout, args.memory_gb, pytest_args
        )
        results[size] = (times, failed, status, stuck, elapsed)
        print(
            f"CHAIN_SIZE={size}: {len(times)} cases, {len(failed)} failed, {status}",
            flush=True,
        )

    reported = {}

    def report(name, problem):
        reported.setdefault(name, []).append(problem)

    for position, size in enumerate(args.sizes):
        _, failed, status, stuck, elapsed = results[size]
        for name in failed:
            report(name, f"fails at {size}")
        if status == "ok":
            continue
        previous = None
        for before in reversed(args.sizes[:position]):
            previous = results[before][0].get(stuck)
            if previous is not None:
                break
        if stuck and is_culprit(elapsed, previous):
            report(
                stuck,
                f"does not finish at {size} ({status}; it had been running for {elapsed:.0f} s)",
            )
        else:
            finished = len(results[size][0])
            notes.append(
                f"CHAIN_SIZE={size} ended with '{status}' after {finished} cases; the test "
                "that was running is not blamed (it had not been running for long "
                "compared with its time at the previous size). Use --timeout to "
                "give it more time."
            )

    names = {name for times, *_ in results.values() for name in times}
    projected_total, projected = 0.0, {}
    for name in sorted(names):
        series = {
            size: results[size][0][name]
            for size in args.sizes
            if name in results[size][0]
        }
        value = project_cost(series, args.target_size)
        if value is None:
            continue
        projected[name] = (value, series)
        projected_total += value * calls_per_case(value)
        if value > args.max_call_time:
            report(
                name,
                f"projected {value:.0f} s per call at CHAIN_SIZE={args.target_size}",
            )

    sizes_with_data = [size for size in args.sizes if results[size][0]]
    if len(sizes_with_data) < 2 and not reported:
        print(
            f"\nNot enough data: cases finished at {len(sizes_with_data)} of the "
            f"{len(args.sizes)} sizes, and at least two are needed to compare "
            "(see the status of each size above)."
        )
        for note in notes:
            print(f"  {note}")
        return 3

    if projected:
        slowest = max(projected, key=lambda name: projected[name][0])
        print(
            f"\nProjected at CHAIN_SIZE={args.target_size} (the growth of the last steps "
            f"continues): the slowest call, {projected[slowest][0]:.1f} s "
            f"({slowest.split('::')[-1]}); all the {len(projected)} cases, about "
            f"{projected_total / 60:.0f} min of calls (without importing the modules "
            "or profiling)."
        )
    for note in notes:
        print(f"\nNote: {note}")
    if not reported:
        print(
            f"\nNo case is projected to take more than {args.max_call_time:g} s per call."
        )
        return 0
    print(f"\n{len(reported)} cases to review:")
    for name in sorted(reported):
        series = " ".join(
            f"{size}:{results[size][0][name] * 1e3:.1f}ms"
            for size in args.sizes
            if name in results[size][0]
        )
        print(f"  {name}\n      {'; '.join(reported[name])}\n      {series}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
