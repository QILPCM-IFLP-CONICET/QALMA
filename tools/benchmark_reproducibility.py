"""Reproducibility of the statistics of ``pytest-benchmark``.

``tools/compare_benchmarks.py`` flags a benchmark when its time changes by more
than a tolerance. If the same code is measured several times, every flag is a
false alarm: this tool counts them, for each statistic (``mean``, ``median`` or
``min``) and each way of measuring the spread of a run (``stddev``, ``iqr`` or
``none``), from the files of runs of the *same commit* (``make benchmark-<set>``
several times, without changing the code)::

    python tools/benchmark_reproducibility.py run1.json run2.json run3.json

It reports

* the spread of each statistic across the runs, ``max / min - 1`` per benchmark
  (median, 90th percentile and maximum over the benchmarks), and
* the fraction of the ordered pairs of runs and benchmarks that
  ``compare_benchmarks`` would flag as a regression (false alarms), and the
  fraction that it flags when the times of the second run are multiplied by
  ``1 + slowdown`` (``--slowdown``, 10% by default). That scales every
  statistic equally, so it only measures how wide each tolerance is, not
  whether the statistic follows a change of the distribution of the rounds.

The files must come from the same machine, with the same ``CHAIN_SIZE`` and
number of BLAS threads. The tool prints, for each file, the conditions that it
records and its *speed factor*, the median over the benchmarks of the ratio
between its median time and that of the first file. If the factors differ
(the power profile or the temperature of a laptop, other jobs on the machine),
the runs do not measure the reproducibility of the statistics but a change of
the speed of the machine; ``--correct-drift`` divides the times of each run by
its factor, and ``--drop-slow TOL`` discards the runs whose factor differs from
the median one by more than ``TOL`` (a single run in the middle of other load
changes the statistics of all the pairs that include it).
"""

import argparse
import itertools
import json
import ntpath
import statistics
import sys
from typing import Dict, List, Sequence, Tuple

from compare_benchmarks import compare_benchmarks

#: Statistics of the rounds that can be used as the time of a benchmark.
STATS = ("mean", "median", "min")

#: Measures of the spread of the rounds of a run, added to the tolerance.
SPREADS = ("stddev", "iqr", "none")


def load_runs(filenames: Sequence[str]) -> List[dict]:
    """The ``stats`` of each benchmark of each file: a list of maps
    ``fullname -> stats``."""
    runs = []
    for filename in filenames:
        with open(filename, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        runs.append({b["fullname"]: b["stats"] for b in data["benchmarks"]})
    return runs


def run_info(filename: str) -> dict:
    """The conditions that a file records: date, commit, ``CHAIN_SIZE``,
    profiling, and the threads of BLAS (``None`` if the file does not say)."""
    with open(filename, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    extra = {}
    for bench in data["benchmarks"]:
        extra = bench.get("extra_info") or {}
        if extra:
            break
    blas = extra.get("blas") or {}
    return {
        # ntpath understands both "/" and "\\", whatever the platform.
        "file": ntpath.basename(filename),
        "datetime": str(data.get("datetime", ""))[:19],
        "chain_size": extra.get("chain_size"),
        "profiled": extra.get("profiled"),
        "threads": blas.get("concurrent_threads", blas.get("total_threads")),
    }


def common_names(runs: Sequence[dict]) -> List[str]:
    """The benchmarks present in all the runs."""
    names = set(runs[0])
    for run in runs[1:]:
        names &= set(run)
    return sorted(names)


def speed_factors(runs: Sequence[dict], names: Sequence[str]) -> List[float]:
    """The speed factor of each run: the median, over the benchmarks, of the
    ratio between its median time and the one of the first run."""
    return [
        statistics.median(
            run[name]["median"] / runs[0][name]["median"] for name in names
        )
        for run in runs
    ]


#: The statistics of ``pytest-benchmark`` that are times.
TIME_STATS = ("min", "max", "mean", "median", "stddev", "iqr")


def correct_drift(runs: Sequence[dict], names: Sequence[str]) -> List[dict]:
    """The runs with every time divided by the speed factor of its run."""
    corrected = []
    for run, factor in zip(runs, speed_factors(runs, names)):
        corrected.append(
            {
                name: {
                    key: (value / factor if key in TIME_STATS else value)
                    for key, value in run[name].items()
                }
                for name in names
            }
        )
    return corrected


def drop_slow_runs(
    runs: Sequence[dict], names: Sequence[str], tolerance: float
) -> List[int]:
    """The indices of the runs whose speed factor differs from the median of
    the factors by more than ``tolerance`` (a relative change), in either
    direction. All the runs are kept if fewer than two would remain."""
    factors = speed_factors(runs, names)
    typical = statistics.median(factors)
    kept = [
        k
        for k, factor in enumerate(factors)
        if 1.0 / (1.0 + tolerance) <= factor / typical <= 1.0 + tolerance
    ]
    return kept if len(kept) >= 2 else list(range(len(runs)))


def as_values(run: dict, names: Sequence[str], stat: str, spread: str, scale=1.0):
    """The map ``name -> (value, spread)`` that ``compare_benchmarks`` takes."""
    result = {}
    for name in names:
        stats = run[name]
        width = 0.0 if spread == "none" else stats[spread]
        result[name] = (stats[stat] * scale, width * scale)
    return result


def spreads(runs: Sequence[dict], names: Sequence[str], stat: str) -> List[float]:
    """``max / min - 1`` of ``stat`` across the runs, for each benchmark."""
    result = []
    for name in names:
        values = [run[name][stat] for run in runs]
        result.append(max(values) / min(values) - 1.0)
    return result


def alarm_rates(
    runs: Sequence[dict],
    names: Sequence[str],
    stat: str,
    spread: str,
    threshold: float,
    slowdown: float,
) -> Tuple[float, float]:
    """Fraction of benchmarks flagged as slower, over the ordered pairs of runs.

    Returns ``(false_alarms, detections)``: the first compares the runs as they
    are; the second multiplies the times (and spreads) of the new run by
    ``1 + slowdown``.
    """
    flagged, detected, total = 0, 0, 0
    for i, j in itertools.permutations(range(len(runs)), 2):
        ref = as_values(runs[i], names, stat, spread)
        new = as_values(runs[j], names, stat, spread)
        slowed = as_values(runs[j], names, stat, spread, 1.0 + slowdown)
        flagged += compare_benchmarks(ref, new, threshold)[1]
        detected += compare_benchmarks(ref, slowed, threshold)[1]
        total += len(names)
    return flagged / total, detected / total


def report(
    runs: Sequence[dict],
    threshold: float,
    slowdown: float,
    infos: Sequence[dict] = (),
    drift: bool = False,
    drop_tolerance: float = 0.0,
) -> Dict[str, List[float]]:
    """Print the tables for all the statistics. Returns the spreads by stat."""
    names = common_names(runs)
    if not names:
        raise ValueError("The runs have no benchmark in common.")
    print(f"{len(runs)} runs, {len(names)} benchmarks in common.\n")
    if drop_tolerance > 0.0:
        kept = drop_slow_runs(runs, names, drop_tolerance)
        for k in sorted(set(range(len(runs))) - set(kept)):
            name = infos[k]["file"] if infos else f"run {k + 1}"
            print(f"Dropped {name}: its speed differs from the median run.")
        runs = [runs[k] for k in kept]
        infos = [infos[k] for k in kept] if infos else infos
        print(f"{len(runs)} runs kept.")
    factors = speed_factors(runs, names)
    print("Runs (speed factor: median time relative to the first run):")
    for k, factor in enumerate(factors):
        info = infos[k] if infos else {}
        print(
            f"  {k + 1:2d} factor {factor:5.2f}  {info.get('datetime', ''):19s} "
            f"threads={info.get('threads')} chain_size={info.get('chain_size')} "
            f"profiled={info.get('profiled')}  {info.get('file', '')}"
        )
    for key in ("chain_size", "profiled", "threads"):
        if len({str(info.get(key)) for info in infos}) > 1:
            print(f"WARNING: the runs differ in {key}: they are not comparable.")
    if max(factors) / min(factors) > 1.2:
        print(
            "WARNING: the speed factors differ by more than 20%: the runs were "
            "made at different speeds of the machine (power profile, "
            "temperature, other jobs)." + ("" if drift else " Try --correct-drift.")
        )
    if drift:
        runs = correct_drift(runs, names)
        print("Times divided by the speed factor of their run.")
    print()
    print("Spread of the statistic across the runs (max / min - 1):")
    print(f"  {'stat':8s} {'median':>8s} {'p90':>8s} {'max':>8s}")
    by_stat = {}
    for stat in STATS:
        values = spreads(runs, names, stat)
        by_stat[stat] = values
        ordered = sorted(values)
        p90 = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
        print(
            f"  {stat:8s} {100 * statistics.median(values):7.1f}% "
            f"{100 * p90:7.1f}% {100 * ordered[-1]:7.1f}%"
        )
    print(
        f"\nBenchmarks flagged as slower (threshold {threshold:.0%}). "
        f"False alarms: same code; detections: +{slowdown:.0%} in the new run."
    )
    print(f"  {'stat':8s} {'spread':8s} {'false alarms':>13s} {'detections':>11s}")
    for stat in STATS:
        for spread in SPREADS:
            false_alarms, detections = alarm_rates(
                runs, names, stat, spread, threshold, slowdown
            )
            print(
                f"  {stat:8s} {spread:8s} {100 * false_alarms:12.1f}% "
                f"{100 * detections:10.1f}%"
            )
    return by_stat


def main(argv=None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", metavar="FILE", help="runs of one commit")
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--slowdown", type=float, default=0.10)
    parser.add_argument(
        "--drop-slow",
        type=float,
        default=0.0,
        metavar="TOL",
        help=(
            "drop the runs whose speed factor differs from the median one by "
            "more than TOL (for instance 0.2), before anything else"
        ),
    )
    parser.add_argument(
        "--correct-drift",
        action="store_true",
        help="divide the times of each run by its speed factor",
    )
    args = parser.parse_args(argv)
    if len(args.files) < 2:
        parser.error("at least two runs are needed")
    try:
        report(
            load_runs(args.files),
            args.threshold,
            args.slowdown,
            [run_info(name) for name in args.files],
            args.correct_drift,
            args.drop_slow,
        )
    except ValueError as err:
        print(err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
