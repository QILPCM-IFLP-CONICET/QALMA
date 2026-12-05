"""Tests of the checks of ``tools/compare_benchmarks.py``, with synthetic results."""

import importlib.util
import json
import pathlib
import sys

import pytest

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "compare_benchmarks.py"


@pytest.fixture(name="tool", scope="module")
def fixture_tool():
    """The module of the tool."""
    # The tool imports ``benchmark_sets``, from its own directory.
    sys.path.insert(0, str(TOOL.parent))
    try:
        spec = importlib.util.spec_from_file_location("compare_benchmarks", TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(TOOL.parent))
    return module


def save(path, scale=1.0, **extra_info):
    """Write a file like the ones of ``--benchmark-save``."""
    benchmarks = [
        {
            "fullname": f"test_module.py::test_case[{name}]",
            "extra_info": dict(extra_info),
            "stats": {
                "mean": time * scale,
                "min": time * scale,
                "median": time * scale,
                "stddev": 0.001 * time,
            },
        }
        for name, time in (("a", 1.0), ("b", 2.0))
    ]
    path.write_text(json.dumps({"benchmarks": benchmarks}))
    return str(path)


def test_the_same_conditions_are_comparable(tool, tmp_path, capsys):
    """Equal size and profiling: compared without messages."""
    ref = save(tmp_path / "ref.json", chain_size=20, profiled=False)
    new = save(tmp_path / "new.json", chain_size=20, profiled=False)
    assert tool.check_chain_sizes(ref, new) is True
    assert tool.check_profiled(ref, new) is True
    assert capsys.readouterr().out == ""


def test_a_profiled_file_is_not_compared_with_one_that_is_not(tool, tmp_path, capsys):
    """The profiler changes the times by a factor that depends on the case."""
    ref = save(tmp_path / "ref.json", profiled=True)
    new = save(tmp_path / "new.json", profiled=False)
    assert tool.check_profiled(ref, new) is False
    assert "NOT COMPARABLE" in capsys.readouterr().out
    assert tool.check_profiled(new, ref) is False
    # both profiled: they can be compared
    other = save(tmp_path / "other.json", profiled=True)
    assert tool.check_profiled(ref, other) is True


def test_old_files_warn(tool, tmp_path, capsys):
    """A file without the record is compared, with a warning."""
    old = save(tmp_path / "old.json")
    new = save(tmp_path / "new.json", profiled=False)
    assert tool.check_profiled(old, new) is True
    assert "does not record if it was profiled" in capsys.readouterr().out
    # both without the record: nothing to say
    assert tool.check_profiled(old, save(tmp_path / "old2.json")) is True
    assert capsys.readouterr().out == ""


def test_different_chain_sizes_are_not_comparable(tool, tmp_path, capsys):
    """The times of different sizes of the chain cannot be compared."""
    ref = save(tmp_path / "ref.json", chain_size=20)
    new = save(tmp_path / "new.json", chain_size=10)
    assert tool.check_chain_sizes(ref, new) is False
    assert "CHAIN_SIZE" in capsys.readouterr().out


def test_main_does_not_compare_profiled_with_not_profiled(tool, tmp_path, capsys):
    """The tool exits with status 3 and does not report differences."""
    ref = save(tmp_path / "ref.json", profiled=True)
    new = save(tmp_path / "new.json", scale=0.4, profiled=False)
    assert tool.main([ref, new]) == 3
    output = capsys.readouterr().out
    assert "NOT COMPARABLE" in output
    assert "PROGRESS" not in output.upper()


def test_main_compares_equal_conditions(tool, tmp_path, capsys):
    """With the same conditions, it compares as always."""
    ref = save(tmp_path / "ref.json", chain_size=20, profiled=False)
    new = save(tmp_path / "new.json", scale=1.5, chain_size=20, profiled=False)
    assert tool.main(["--fail-on-regression", ref, new]) == 2
    assert "REGRESSION" in capsys.readouterr().out


def test_the_latest_file_is_never_a_profiled_one(tool, tmp_path, capsys):
    """The files of a profiled run have a suffix that the search does not match."""
    name = "gram_bench_20261201_9ff1d0a"
    (tmp_path / f"0001_{name}.json").write_text("{}")
    (tmp_path / f"0002_{name}_profiled.json").write_text("{}")
    found = tool.get_latest_bench_file("9ff1d0a", "gram", path=f"{tmp_path}/")
    assert found == str(tmp_path / f"0001_{name}.json")
    capsys.readouterr()


def save_stats(path, stats):
    """A file with one benchmark with the given ``stats``."""
    path.write_text(
        json.dumps({"benchmarks": [{"fullname": "m.py::t", "stats": stats}]})
    )
    return str(path)


STATS = {"mean": 1.5, "median": 1.2, "min": 1.0, "stddev": 0.3, "iqr": 0.1}


def test_the_default_is_the_minimum_without_spread(tool, tmp_path):
    """``load_benchmark`` takes the minimum, and no spread, by default."""
    path = save_stats(tmp_path / "a.json", STATS)
    assert tool.DEFAULT_STAT == "min"
    assert tool.DEFAULT_SPREAD == "none"
    assert tool.load_benchmark(path) == {"m.py::t": (1.0, 0.0)}
    assert tool.load_benchmark(path, "mean", "stddev") == {"m.py::t": (1.5, 0.3)}
    assert tool.load_benchmark(path, "median", "iqr") == {"m.py::t": (1.2, 0.1)}


def test_the_spread_widens_the_tolerance(tool, tmp_path, capsys):
    """A change of 10% is flagged with the minimum alone, and not if the
    spreads of the rounds are added to the tolerance."""
    slow = dict(STATS, min=1.1, mean=1.65, median=1.32)
    ref = save_stats(tmp_path / "ref.json", STATS)
    new = save_stats(tmp_path / "new.json", slow)
    assert tool.main(["--fail-on-regression", ref, new]) == 2
    assert "REGRESSION" in capsys.readouterr().out
    assert tool.main(["--fail-on-regression", "--spread", "stddev", ref, new]) == 0
    assert tool.main(["--fail-on-regression", "--stat", "mean", ref, new]) == 2


def test_the_stat_is_the_one_of_the_command_line(tool, tmp_path, capsys):
    """Only the minimum changed: it is flagged with ``--stat min`` and not
    with ``--stat median``."""
    only_min = dict(STATS, min=1.3)
    ref = save_stats(tmp_path / "ref.json", STATS)
    new = save_stats(tmp_path / "new.json", only_min)
    assert tool.main(["--fail-on-regression", "--stat", "median", ref, new]) == 0
    assert tool.main(["--fail-on-regression", "--stat", "min", ref, new]) == 2
