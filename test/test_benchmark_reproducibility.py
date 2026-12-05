"""Tests of ``tools/benchmark_reproducibility.py``, with synthetic results."""

import importlib.util
import json
import pathlib
import sys

import pytest

TOOL = (
    pathlib.Path(__file__).resolve().parents[1]
    / "tools"
    / "benchmark_reproducibility.py"
)


@pytest.fixture(name="tool", scope="module")
def fixture_tool():
    """The module of the tool."""
    # The tool imports ``compare_benchmarks``, from its own directory.
    sys.path.insert(0, str(TOOL.parent))
    try:
        spec = importlib.util.spec_from_file_location("benchmark_reproducibility", TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(TOOL.parent))
    return module


def save(path, bimodal=False):
    """A file like the ones of ``--benchmark-save``. With ``bimodal`` the run
    had slow rounds: the mean moves 30%, the median and the minimum do not."""
    benchmarks = []
    for name, base in (("a", 1.0), ("b", 2.0), ("c", 4.0)):
        mean = base * (1.3 if bimodal else 1.0)
        benchmarks.append(
            {
                "fullname": f"test_module.py::test_case[{name}]",
                "stats": {
                    "mean": mean,
                    "median": base,
                    "min": 0.98 * base,
                    "stddev": 0.0 if not bimodal else 0.4 * base,
                    "iqr": 0.01 * base,
                },
            }
        )
    path.write_text(json.dumps({"benchmarks": benchmarks}))
    return str(path)


@pytest.fixture(name="runs")
def fixture_runs(tool, tmp_path):
    """Two regular runs and one with slow rounds."""
    files = [
        save(tmp_path / "one.json"),
        save(tmp_path / "two.json"),
        save(tmp_path / "three.json", bimodal=True),
    ]
    return tool.load_runs(files)


def test_the_mean_moves_with_slow_rounds_and_the_median_does_not(tool, runs):
    """The spread across the runs, by statistic."""
    names = tool.common_names(runs)
    assert len(names) == 3
    assert max(tool.spreads(runs, names, "mean")) == pytest.approx(0.3)
    assert max(tool.spreads(runs, names, "median")) == 0.0
    assert max(tool.spreads(runs, names, "min")) == 0.0


def test_false_alarms_and_detections(tool, runs):
    """Without a spread term the mean gives false alarms and the median does
    not; the standard deviation of the slow run widens the tolerance of the
    mean, and a slowdown of 10% is detected with the median and the minimum."""
    names = tool.common_names(runs)

    def rates(stat, spread):
        return tool.alarm_rates(runs, names, stat, spread, 0.05, 0.10)

    # Of the 6 ordered pairs of runs, the new run is the slow one in 2 (a
    # false alarm), and the reference is the slow one in 2: the slowdown of
    # 10% of a regular run is hidden by the 30% of the reference.
    false_alarms, detections = rates("mean", "none")
    assert false_alarms == pytest.approx(2 / 6)
    assert detections == pytest.approx(4 / 6)
    assert rates("median", "none") == (0.0, 1.0)
    assert rates("min", "iqr") == (0.0, 1.0)
    # With the standard deviation of the slow run the mean is silent, but it
    # does not detect a slowdown of 10% on the slow run either.
    false_alarms, detections = rates("mean", "stddev")
    assert false_alarms == 0.0
    assert detections < 1.0


def test_report_and_main(tool, tmp_path, capsys):
    """The command line prints the tables."""
    files = [
        save(tmp_path / "one.json"),
        save(tmp_path / "two.json"),
        save(tmp_path / "three.json", bimodal=True),
    ]
    assert tool.main(files) == 0
    output = capsys.readouterr().out
    assert "3 runs, 3 benchmarks in common." in output
    assert "false alarms" in output
    assert "median" in output


def test_main_needs_two_runs_and_common_benchmarks(tool, tmp_path):
    """One file is a usage error; files without common benchmarks fail."""
    one = save(tmp_path / "one.json")
    with pytest.raises(SystemExit):
        tool.main([one])
    other = tmp_path / "other.json"
    other.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "fullname": "other.py::test_x",
                        "stats": {
                            "mean": 1.0,
                            "median": 1.0,
                            "min": 1.0,
                            "stddev": 0.0,
                            "iqr": 0.0,
                        },
                    }
                ]
            }
        )
    )
    assert tool.main([one, str(other)]) == 1
