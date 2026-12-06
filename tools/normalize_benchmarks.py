"""Normalize the results of ``pytest-benchmark`` by the reference benchmark.

The dashboard runs on shared runners whose CPU and load change from one run to
another, so the raw times of a series jump even if the code does not change.
``test_reference_benchmark`` (``test/benchmark_utils.py``) measures in each run
a fixed task: integer arithmetic, a matrix product and a diagonalization. This tool divides the time of every other
benchmark by that of the reference of the *same* run, and writes the ratios in
the format ``customSmallerIsBetter`` of ``github-action-benchmark``::

    python tools/normalize_benchmarks.py output.json normalized.json

The ratio removes what scales the whole run (the speed of the CPU). It does
not remove contention that affects some benchmarks more than others.
"""

import argparse
import json
import pathlib
import sys
from typing import List

#: Name of the benchmark that calibrates the machine.
REFERENCE = "test_reference_benchmark"

#: Name of the task of the reference in the units. Change it with the task, so
#: the dashboard tells apart the values measured with different references.
REFERENCE_NAME = "mixed reference"

#: Statistics of ``pytest-benchmark`` that can be used.
STATS = ("min", "median", "mean")


def reference_time(benchmarks: List[dict], stat: str) -> float:
    """The statistic of the reference benchmark of the run."""
    times = [
        b["stats"][stat] for b in benchmarks if b["name"].split("[")[0] == REFERENCE
    ]
    if not times:
        raise ValueError(f"The results have no {REFERENCE}")
    value = max(times) if len(times) > 1 else times[0]
    if value <= 0:
        raise ValueError(f"The time of {REFERENCE} is not positive")
    return value


def normalize(data: dict, stat: str = "median") -> List[dict]:
    """Return the entries ``customSmallerIsBetter``: ``stat`` of each benchmark
    divided by ``stat`` of the reference of the same run."""
    if stat not in STATS:
        raise ValueError(f"stat must be one of {STATS}")
    benchmarks = data["benchmarks"]
    reference = reference_time(benchmarks, stat)
    entries = []
    for bench in benchmarks:
        if bench["name"].split("[")[0] == REFERENCE:
            continue
        seconds = bench["stats"][stat]
        entries.append(
            {
                "name": bench["fullname"],
                "unit": f"time / {REFERENCE_NAME} ({stat}, lower is better)",
                "value": seconds / reference,
                "extra": f"{stat}: {seconds:.6g} s; reference: {reference:.6g} s",
            }
        )
    return entries


def main(argv=None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=pathlib.Path, help="--benchmark-json file")
    parser.add_argument("output", type=pathlib.Path, help="normalized json file")
    parser.add_argument("--stat", choices=STATS, default="median")
    args = parser.parse_args(argv)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    entries = normalize(data, args.stat)
    args.output.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(f"{len(entries)} benchmarks normalized by {REFERENCE} ({args.stat})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
