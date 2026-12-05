"""Tests of ``tools/benchmark_reproducibility.py``, with synthetic results."""

import importlib.util
import json
import os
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


def save_scaled(path, factor):
    """A regular file whose times are multiplied by ``factor``."""
    data = json.loads(pathlib.Path(save(path)).read_text())
    for bench in data["benchmarks"]:
        for key in ("mean", "median", "min", "stddev", "iqr"):
            bench["stats"][key] *= factor
    pathlib.Path(path).write_text(json.dumps(data))
    return str(path)


def test_the_speed_factor_and_its_correction(tool, tmp_path, capsys):
    """A run made at half the speed is not a source of false alarms once its
    factor is removed, and the tool warns about it."""
    files = [
        save_scaled(tmp_path / "a.json", 1.0),
        save_scaled(tmp_path / "b.json", 2.0),
        save_scaled(tmp_path / "c.json", 1.0),
    ]
    runs = tool.load_runs(files)
    names = tool.common_names(runs)
    assert tool.speed_factors(runs, names) == pytest.approx([1.0, 2.0, 1.0])
    corrected = tool.correct_drift(runs, names)
    assert max(tool.spreads(corrected, names, "median")) == pytest.approx(0.0)
    assert tool.alarm_rates(runs, names, "median", "none", 0.05, 0.1)[0] > 0
    assert tool.alarm_rates(corrected, names, "median", "none", 0.05, 0.1)[0] == 0

    assert tool.main(files) == 0
    assert "Try --correct-drift" in capsys.readouterr().out
    assert tool.main(files + ["--correct-drift"]) == 0
    output = capsys.readouterr().out
    assert "divided by the speed factor" in output
    assert "Try --correct-drift" not in output


def test_the_conditions_of_the_runs_are_shown(tool, tmp_path, capsys):
    """Runs of different sizes of the chain are reported as not comparable."""
    files = []
    for name, size in (("a", 10), ("b", 20)):
        path = pathlib.Path(save(tmp_path / f"{name}.json"))
        data = json.loads(path.read_text())
        for bench in data["benchmarks"]:
            bench["extra_info"] = {"chain_size": size, "profiled": False}
        path.write_text(json.dumps(data))
        files.append(str(path))
    assert tool.run_info(files[0])["chain_size"] == 10
    assert tool.main(files) == 0
    assert "differ in chain_size" in capsys.readouterr().out


def test_a_single_slow_run_can_be_dropped(tool, tmp_path, capsys):
    """One run at half the speed among regular ones is dropped, and the
    others are compared without false alarms."""
    files = [
        save_scaled(tmp_path / f"{name}.json", factor)
        for name, factor in (("a", 1.0), ("b", 1.0), ("c", 1.01), ("d", 1.9))
    ]
    runs = tool.load_runs(files)
    names = tool.common_names(runs)
    assert tool.drop_slow_runs(runs, names, 0.2) == [0, 1, 2]

    assert tool.main(files + ["--drop-slow", "0.2"]) == 0
    output = capsys.readouterr().out
    assert "Dropped d.json" in output
    assert "3 runs kept." in output
    assert "WARNING: the speed factors" not in output


@pytest.mark.skipif(os.name == "nt", reason="needs a backslash in a file name")
def test_run_info_file_name_without_directories(tool, tmp_path):
    """Paths with ``\\`` separators (Windows) lose their directories too."""
    path = save_scaled(tmp_path / "some\\dir\\d.json", 1.0)
    assert tool.run_info(path)["file"] == "d.json"


def test_the_runs_are_kept_if_fewer_than_two_would_remain(tool, tmp_path):
    """With two runs of different speeds there is no typical run to keep."""
    files = [
        save_scaled(tmp_path / "a.json", 1.0),
        save_scaled(tmp_path / "b.json", 3.0),
    ]
    runs = tool.load_runs(files)
    assert tool.drop_slow_runs(runs, tool.common_names(runs), 0.2) == [0, 1]
