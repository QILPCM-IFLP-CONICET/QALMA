"""Tests of ``tools/normalize_benchmarks.py``."""

import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(name="tool", scope="module")
def fixture_tool():
    """The module of the tool."""
    path = ROOT / "tools" / "normalize_benchmarks.py"
    spec = importlib.util.spec_from_file_location("normalize_benchmarks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(speed: float) -> dict:
    """A run on a machine ``speed`` times slower."""

    def bench(name, fullname, seconds):
        value = seconds * speed
        return {
            "name": name,
            "fullname": fullname,
            "stats": {"min": value, "median": value, "mean": value},
        }

    return {
        "benchmarks": [
            bench("test_reference_benchmark", "t.py::test_reference_benchmark", 1e-3),
            bench("test_case[a-1]", "t.py::test_case[a-1]", 0.5),
        ]
    }


def test_ratio_does_not_depend_on_the_speed_of_the_machine(tool):
    """The same code on a machine twice as slow gives the same series."""
    fast = tool.normalize(_run(1.0))
    slow = tool.normalize(_run(2.0))
    assert [e["name"] for e in fast] == ["t.py::test_case[a-1]"]
    assert fast[0]["value"] == pytest.approx(500.0)
    assert slow[0]["value"] == pytest.approx(fast[0]["value"])


def test_reference_is_not_a_series(tool):
    """The reference is only the unit."""
    names = [e["name"] for e in tool.normalize(_run(1.0))]
    assert all("reference" not in name for name in names)


def test_missing_reference_fails(tool):
    """Without the reference there is nothing to normalize by."""
    data = _run(1.0)
    data["benchmarks"] = data["benchmarks"][1:]
    with pytest.raises(ValueError):
        tool.normalize(data)


def test_command_line(tool, tmp_path):
    """The command line writes the entries of ``customSmallerIsBetter``."""
    source = tmp_path / "in.json"
    target = tmp_path / "out.json"
    source.write_text(json.dumps(_run(1.0)), encoding="utf-8")
    assert tool.main([str(source), str(target), "--stat", "min"]) == 0
    entries = json.loads(target.read_text(encoding="utf-8"))
    assert set(entries[0]) == {"name", "unit", "value", "extra"}
