"""Test of ``tools/benchmark_scaling.py`` with a synthetic module."""

import importlib.util
import pathlib

import pytest

pytest.importorskip("pytest_benchmark")

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "benchmark_scaling.py"

SYNTHETIC = """
import os
import time

SIZE = int(os.environ["CHAIN_SIZE"])


def test_flat():
    time.sleep(0.01)


def test_exponential():
    time.sleep(0.002 * 2**SIZE)


def test_fails_with_large_sizes():
    assert SIZE < 8
"""


@pytest.fixture(name="tool", scope="module")
def fixture_tool():
    """The module of the tool."""
    spec = importlib.util.spec_from_file_location("benchmark_scaling", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reports_exponential_and_failing_cases(tool, tmp_path, capsys):
    """An exponential case and a case that fails are reported; a flat one is not."""
    module = tmp_path / "test_synthetic.py"
    module.write_text(SYNTHETIC)
    status = tool.main(["--sizes", "4", "6", "8", str(module)])
    output = capsys.readouterr().out
    assert status == 1
    assert "test_exponential" in output
    assert "projected" in output and "per call at CHAIN_SIZE=20" in output
    assert "fails at 8" in output
    # the name of a test is reported only in the list of cases to review
    assert output.count("test_flat") == 0


def test_a_flat_module_is_clean(tool, tmp_path, capsys):
    """A module whose cost does not grow gives no report."""
    module = tmp_path / "test_flat_only.py"
    module.write_text(SYNTHETIC.split("def test_exponential")[0])
    status = tool.main(["--sizes", "4", "6", str(module)])
    output = capsys.readouterr().out
    assert status == 0
    assert "No case is projected to take more than 60 s per call" in output


@pytest.mark.parametrize(
    ["argv", "expected"],
    [
        (
            ["--sizes", "10", "12", "14", "a.py", "b.py"],
            ["--sizes", "10,12,14", "a.py", "b.py"],
        ),
        (
            ["a.py", "--sizes", "6", "8", "--timeout", "3"],
            ["a.py", "--sizes", "6,8", "--timeout", "3"],
        ),
        (["--sizes=10", "a.py"], ["--sizes=10", "a.py"]),
        (["--sizes", "a.py"], ["--sizes", "", "a.py"]),
        (["a.py"], ["a.py"]),
    ],
)
def test_the_files_may_follow_the_sizes(tool, argv, expected):
    """``--sizes 10 12 14 file.py`` is how the Makefile calls the tool."""
    assert tool.join_sizes(argv) == expected


def test_files_after_the_sizes(tool, tmp_path, capsys):
    """The command of ``make benchmark-scaling``: the files come right after the sizes."""
    module = tmp_path / "test_flat_only.py"
    module.write_text(SYNTHETIC.split("def test_exponential")[0])
    status = tool.main(["--sizes", "4", "6", str(module)])
    output = capsys.readouterr().out
    assert status == 0
    assert "CHAIN_SIZE=4" in output and "CHAIN_SIZE=6" in output


def test_sizes_without_integers(tool, tmp_path, capsys):
    """``--sizes`` without integers is a usage error."""
    with pytest.raises(SystemExit) as error:
        tool.main(["--sizes", str(tmp_path / "test_x.py")])
    assert error.value.code == 2
    assert "needs at least one integer" in capsys.readouterr().err


def test_no_data_is_not_a_clean_report(tool, tmp_path, capsys):
    """If no case finishes, the tool does not say that nothing grows."""
    module = tmp_path / "test_flat_only.py"
    module.write_text(SYNTHETIC.split("def test_exponential")[0])
    status = tool.main(["--sizes", "4", "6", "--timeout", "0.01", str(module)])
    output = capsys.readouterr().out
    assert status == 3
    assert "Not enough data" in output
    assert "No case is projected" not in output


def test_projection_repeats_the_growth_of_the_last_step(tool):
    """The growth per site between the two largest sizes continues to the target."""
    assert tool.project_cost({4: 0.1, 6: 0.2}, 10) == pytest.approx(0.8)
    # the smaller of the growths of the last two steps: a noisy point does not decide
    assert tool.project_cost({4: 1.0, 6: 1.0, 8: 4.0}, 10) == pytest.approx(4.0)
    assert tool.project_cost({4: 0.1, 6: 0.2, 8: 0.8}, 10) == pytest.approx(1.6)
    # an exponential grows in both steps
    assert tool.project_cost({4: 0.1, 6: 0.4, 8: 1.6}, 10) == pytest.approx(6.4)
    # only the three largest sizes count
    assert tool.project_cost({2: 5.0, 4: 0.1, 6: 0.2, 8: 0.4}, 10) == pytest.approx(0.8)
    # a target below the largest size does not shrink the time
    assert tool.project_cost({4: 0.1, 6: 0.2}, 5) == pytest.approx(0.2)
    # the times below 1 ms are noise
    assert tool.project_cost({4: 1.0e-6, 6: 1.0e-4}, 20) == pytest.approx(1.0e-3)
    # not enough sizes
    assert tool.project_cost({4: 0.1}, 20) is None
    assert tool.project_cost({}, 20) is None


@pytest.mark.parametrize(
    ["elapsed", "previous", "expected"],
    [
        (100.0, None, True),
        (20.0, None, False),
        (3.0, 0.5, False),
        (9.0, 0.5, False),
        (12.0, 1.0, True),
        (60.0, 20.0, False),
        (150.0, 20.0, True),
    ],
)
def test_who_is_to_blame_for_a_timeout(tool, elapsed, previous, expected):
    """A test is blamed only if it had been running for much longer than before."""
    assert tool.is_culprit(elapsed, previous) is expected


@pytest.mark.parametrize(
    ["seconds", "calls"], [(1.0, 4), (0.01, 4), (0.002, 11), (1.0e-4, 31)]
)
def test_calls_per_case(tool, seconds, calls):
    """The calls of ``run_benchmark``: the unmeasured one and the rounds."""
    assert tool.calls_per_case(seconds) == calls


LONG = """
import time


def make(index):
    def test():
        time.sleep(0.05)

    return test


for _index in range(80):
    globals()[f"test_case_{_index:02d}"] = make(_index)
"""


def test_a_long_run_is_not_blamed_on_a_test(tool, tmp_path, capsys):
    """If every test is fast but the run exceeds the limit, no test is blamed."""
    module = tmp_path / "test_long.py"
    module.write_text(LONG)
    status = tool.main(["--sizes", "4", "6", "--timeout", "2.5", str(module)])
    output = capsys.readouterr().out
    assert "timeout" in output
    assert "is not blamed" in output
    assert "does not finish" not in output
    assert status == 0
