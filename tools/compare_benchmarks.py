import argparse
import glob
import json
import platform
import subprocess
import sys

from benchmark_sets import benchmark_sets


def compare_benchmarks(ref_bench, new_bench, threshold=0.05):
    """Compare two sets of benchmarks.

    Parameters
    ----------
    ref_bench, new_bench : dict
        Map from the full name of each benchmark to ``(value, spread)``, as
        returned by :func:`load_benchmark`.
    threshold : float
        Relative change, with respect to the reference, that is tolerated
        in addition to the sum of the spreads of both runs (zero by default,
        see :func:`load_benchmark`).

    Returns
    -------
    (list[str], int)
        The lines of the report, and the number of benchmarks that got
        slower than the reference beyond the tolerance.
    """
    summary = []
    regressions = 0
    for name in ref_bench:
        if name not in new_bench:
            summary.append(f"{name}: Missing in new benchmark")
            continue
        mean_ref, std_ref = ref_bench[name]
        mean_new, std_new = new_bench[name]
        diff = mean_new - mean_ref
        # just consider changes larger than a relative ``threshold`` of the
        # reference, plus the sum of the spreads of both cases:
        threshold_diff = std_ref + std_new + threshold * mean_ref
        if abs(diff) > threshold_diff:
            pct = abs(diff) / mean_ref * 100
            if diff > 0:
                regressions += 1
                direction, color = f"regression {pct:.2f}%", "\033[91m"
            else:
                direction, color = f"progress {pct:.2f}%", "\033[92m"
            summary.append(
                f"{color}{direction.upper()} \033[0m {name}: ({mean_ref:.6f} -> {mean_new:.6f}, "
                f"Δ={diff:.6f}, threshold={threshold_diff:.6f})"
            )
    for name in new_bench:
        if name not in ref_bench:
            summary.append(f"{name}: Missing in reference benchmark (new)")
    return summary, regressions


def load_chain_sizes(filename):
    """Sizes of the chain (``CHAIN_SIZE``) with which a file was produced.

    Returns the set of the sizes recorded in the ``extra_info`` of its
    benchmarks. It is empty if the file does not record them (files saved
    before it was stored, or benchmarks that do not use ``test.helper``).
    """
    with open(filename, "r") as f:
        data = json.load(f)
    sizes = set()
    for bench in data["benchmarks"]:
        size = bench.get("extra_info", {}).get("chain_size")
        if size is not None:
            sizes.add(size)
    return sizes


def check_chain_sizes(ref_file, new_file):
    """Tell if the benchmarks of two files can be compared.

    Prints the reason if they cannot: they were run with different sizes of
    the chain, which changes all the times.
    """
    ref_sizes = load_chain_sizes(ref_file)
    new_sizes = load_chain_sizes(new_file)
    if ref_sizes and new_sizes and ref_sizes != new_sizes:
        print(
            "NOT COMPARABLE: CHAIN_SIZE of the reference "
            f"{sorted(ref_sizes)} differs from the new one {sorted(new_sizes)}."
        )
        return False
    if bool(ref_sizes) != bool(new_sizes):
        missing = "reference" if not ref_sizes else "new"
        print(
            f"Warning: the {missing} file does not record CHAIN_SIZE (saved "
            "before it was stored?). Make sure that both were run with the "
            "same size."
        )
    return True


def load_profiled(filename):
    """The values of ``extra_info["profiled"]`` of the benchmarks of a file.

    The set is empty if the file does not record it (files saved before the
    profiler was optional: they were all profiled).
    """
    with open(filename, "r") as f:
        data = json.load(f)
    return {
        bool(bench["extra_info"]["profiled"])
        for bench in data["benchmarks"]
        if "profiled" in bench.get("extra_info", {})
    }


def check_profiled(ref_file, new_file):
    """Tell if two files were saved in the same conditions of profiling.

    A profiled run multiplies by 2.5 to 3 the times of the cases of pure Python,
    and not equally for all of them, so the files cannot be compared.
    """
    ref_profiled = load_profiled(ref_file)
    new_profiled = load_profiled(new_file)
    if ref_profiled and new_profiled and ref_profiled != new_profiled:
        print(
            "NOT COMPARABLE: the reference "
            f"{'was' if True in ref_profiled else 'was not'} profiled and the "
            f"new one {'was' if True in new_profiled else 'was not'}."
        )
        return False
    if bool(ref_profiled) != bool(new_profiled):
        missing = "reference" if not ref_profiled else "new"
        print(
            f"Warning: the {missing} file does not record if it was profiled. The "
            "files saved by make benchmark-<set> before the profiler became "
            "optional were profiled, with times 2.5 to 3 times larger in the cases "
            "of pure Python."
        )
    return True


def get_latest_bench_file(commit_hash, benchmark_set, path=None):
    print("commit hash", commit_hash)
    if path is None:
        plat = platform.system()
        impl = platform.python_implementation()
        ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        bits = platform.architecture()[0]
        platform_path = f"{plat}-{impl}-{ver}-{bits}"
        path = f".benchmarks/{platform_path}/"

    files = sorted(
        glob.glob(path + f"*{benchmark_set}*{commit_hash}.json"),
        reverse=True,
    )
    return files[0] if files else None


def get_commit_hash(ref="HEAD"):
    return (
        subprocess.check_output(["git", "rev-parse", "--short", ref]).decode().strip()
    )


#: Statistic used as the time of each benchmark by default. The minimum of the
#: rounds is the most reproducible: in five runs of the same code of a set of
#: 25 benchmarks (a laptop) its spread across runs was 2.7% (median over the
#: benchmarks), against 4.2% for the median and 7.4% for the mean
#: (``tools/benchmark_reproducibility.py``).
DEFAULT_STAT = "min"

#: Measure of the spread of the rounds that is added to the tolerance by
#: default: none. With the standard deviation or the interquartile range the
#: tolerance is so wide that a synthetic slowdown of 10% is flagged in 15-25% of
#: the benchmarks; without a spread term, with the minimum, in 97% of them, with
#: 3% of false alarms (same runs, threshold 5%).
DEFAULT_SPREAD = "none"


def load_benchmark(filename, stat=DEFAULT_STAT, spread=DEFAULT_SPREAD):
    """Load a ``--benchmark-save`` file as a map name -> (stat, spread).

    ``stat`` is the statistic of ``bench["stats"]`` used as the time of each
    benchmark (``"min"``, ``"median"`` or ``"mean"``). ``spread`` is the
    measure of the dispersion of the rounds that the comparison adds to its
    tolerance (``"stddev"``, ``"iqr"``, or ``"none"`` for zero).
    """
    with open(filename, "r") as f:
        data = json.load(f)
    result = {}
    for bench in data["benchmarks"]:
        name = bench["fullname"]
        value = bench["stats"][stat]
        width = 0.0 if spread == "none" else bench["stats"][spread]
        result[name] = (value, width)
    return result


def _compare_files(ref_file, new_file, stat, threshold, spread=DEFAULT_SPREAD):
    """Print the comparison of two files.

    Returns ``(regressions, comparable)``: the number of benchmarks that got
    slower, and whether the files could be compared.
    """
    comparable = check_chain_sizes(ref_file, new_file)
    comparable = check_profiled(ref_file, new_file) and comparable
    if not comparable:
        return 0, False
    ref_bench = load_benchmark(ref_file, stat, spread)
    new_bench = load_benchmark(new_file, stat, spread)
    lines, regressions = compare_benchmarks(ref_bench, new_bench, threshold)
    if not lines:
        print("No significant changes found.")
    else:
        for line in lines:
            print(line)
    return regressions, True


def main(argv=None):
    """Entry point. Returns the exit code."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare benchmarks saved with --benchmark-save. Without files, "
            "compare the last benchmarks of the current branch with the ones "
            "of the master branch."
        )
    )

    parser.add_argument(
        "--reference",
        type=str,
        default="",
        help=(
            "branch name or hash to be used as the reference. " "(default: 'master')"
        ),
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help=(
            "Relative change, with respect to the reference, tolerated in "
            "addition to the spreads of both runs (default: 0.05)"
        ),
    )
    parser.add_argument(
        "--stat",
        choices=("mean", "median", "min"),
        default=DEFAULT_STAT,
        help=f"Statistic used as the time of each benchmark (default: {DEFAULT_STAT})",
    )
    parser.add_argument(
        "--spread",
        choices=("stddev", "iqr", "none"),
        default=DEFAULT_SPREAD,
        help=(
            "Measure of the dispersion of the rounds added to the tolerance "
            f"(default: {DEFAULT_SPREAD})"
        ),
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help=(
            "Exit with status 2 if any benchmark became slower. (The status "
            "is 3 if the files were run with a different CHAIN_SIZE, so they "
            "were not compared.)"
        ),
    )
    parser.add_argument(
        "files",
        metavar="FILE",
        nargs="*",
        help="None, or the reference and the new benchmark files",
    )
    args = parser.parse_args(argv)

    if len(args.files) not in (0, 2):
        parser.error("expected no files, or <reference_bench.json> <new_bench.json>")

    regressions = 0
    incomparable = 0
    if not args.files:
        reference = args.reference or "master"
        reference_hash = get_commit_hash(reference)
        current_hash = get_commit_hash("HEAD")

        for bench_set in benchmark_sets():
            print("\n", 60 * "-")
            ref_file = get_latest_bench_file(reference_hash, bench_set)
            new_file = get_latest_bench_file(current_hash, bench_set)

            if ref_file and new_file:
                print(
                    f"    Comparing {ref_file} ({reference}) to {new_file} (current branch)"
                )
                found, comparable = _compare_files(
                    ref_file, new_file, args.stat, args.threshold, args.spread
                )
                regressions += found
                incomparable += not comparable
            else:
                if not ref_file:
                    print(f"{bench_set} not found for {reference_hash}.")
                if not new_file:
                    print(f"{bench_set} not found for {current_hash}.")
    else:
        ref_file, new_file = args.files
        found, comparable = _compare_files(
            ref_file, new_file, args.stat, args.threshold, args.spread
        )
        regressions += found
        incomparable += not comparable

    if incomparable:
        return 3
    if regressions and args.fail_on_regression:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
