"""Launcher of the applications of ALPS 2.x, with stand-in executables.

The stand-ins are scripts that write the files that ALPS writes (a copy of a
result file written by ALPS 2.3.0) and record their command line, so that the
launcher is tested without ALPS. See ``test_alps_integration.py`` for the real
applications.
"""

import json
import os
import stat
import sys
import warnings

import pytest

from qalma.io.alps import export_alps_job
from qalma.io.alps_results import read_alps_results
from qalma.io.alps_run import (
    AlpsRunError,
    AlpsRunWarning,
    find_alps_application,
    run_alps_checksign,
    run_alps_job,
)
from qalma.model import build_system

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="the stand-ins are POSIX scripts"
)

DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
RESULT = os.path.join(DATA, "alps_fulldiag_chain6.task1.out.h5")

APPLICATION = """#!{python}
import json, os, shutil, sys
args = sys.argv[1:]
with open("calls.jsonl", "a") as log:
    log.write(json.dumps({{"name": {name!r}, "args": args, "cwd": os.getcwd()}}) + "\\n")
mode = {mode!r}
job = os.path.basename(args[-1])
if mode in ("ok", "warn"):
    if mode == "warn":
        print("Warning: Hamiltonian has a sign problem and EPSILON=0; make sure that EPSILON is ergodic.")
        print("Warning: hamiltonian has a sign problem.")
        print("Warning: hamiltonian has a sign problem.")
    prefix = job[: -len(".in.xml")]
    tasks = sorted(f for f in os.listdir(".") if f.startswith(prefix + ".task") and f.endswith(".in.xml"))
    for task in tasks:
        shutil.copy({result!r}, task[: -len(".in.xml")] + ".out.h5")
elif mode == "silent_failure":
    print("Cannot find file qalma.lattices.xml")
elif mode == "error":
    sys.stderr.write("something went wrong\\n")
    sys.exit(3)
elif mode == "crash_after_output":
    prefix = job[: -len(".in.xml")]
    tasks = sorted(f for f in os.listdir(".") if f.startswith(prefix + ".task") and f.endswith(".in.xml"))
    for task in tasks:
        shutil.copy({result!r}, task[: -len(".in.xml")] + ".out.h5")
    sys.stderr.write("nnonzero reached the maximum value. Please increase THERMALIZATION or set INITIAL_CUTOFF\\n")
    sys.exit(255)
"""


def make_application(directory, name, mode="ok"):
    path = directory / name
    path.write_text(
        APPLICATION.format(python=sys.executable, name=name, mode=mode, result=RESULT)
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def calls(directory):
    with open(directory / "calls.jsonl") as stream:
        return [json.loads(line) for line in stream]


@pytest.fixture
def job(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        system = build_system("chain lattice", "spin", L=6, J=1)
    return export_alps_job(system, tmp_path / "run", "job", parameters=[{}, {}])


def test_find_application(tmp_path, monkeypatch):
    path = make_application(tmp_path, "fulldiag")
    assert find_alps_application("fulldiag", tmp_path) == str(path)
    monkeypatch.setenv("ALPS_BIN", str(tmp_path))
    assert find_alps_application("fulldiag") == str(path)
    with pytest.raises(AlpsRunError, match="not found"):
        find_alps_application("not_an_alps_application")


def test_run_job(tmp_path, job):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_application(bin_dir, "fulldiag")
    run = run_alps_job(job, "fulldiag", bin_dir=bin_dir)
    (call,) = calls(tmp_path / "run")
    assert call["args"] == ["--write-xml", "job.in.xml"]
    assert os.path.samefile(call["cwd"], job.directory)
    assert [os.path.basename(p) for p in run.result_files] == [
        "job.task1.out.h5",
        "job.task2.out.h5",
    ]
    results = run.results()
    assert len(results) == 2
    assert results[0].parameters["LATTICE"] == "chain lattice"
    assert len(results[1].energies) == 64
    assert read_alps_results(run.result_files[0]).energies.size == 64


def test_time_limit_and_extra_arguments(tmp_path, job):
    make_application(tmp_path, "dirloop_sse")
    run_alps_job(
        job, "dirloop_sse", bin_dir=tmp_path, time_limit=5, extra_args=["--Tmin", "1"]
    )
    (call,) = calls(tmp_path / "run")
    assert call["args"] == ["--write-xml", "-T", "5", "--Tmin", "1", "job.in.xml"]


def test_silent_failure_is_detected(tmp_path, job):
    """ALPS exits with status 0 when it does not find a library."""
    make_application(tmp_path, "fulldiag", mode="silent_failure")
    with pytest.raises(AlpsRunError, match="Cannot find file qalma.lattices.xml") as e:
        run_alps_job(job, "fulldiag", bin_dir=tmp_path)
    assert "job.task1.out.h5" in str(e.value)
    assert "exit status: 0" in str(e.value)


def test_error_status_with_stderr(tmp_path, job):
    make_application(tmp_path, "fulldiag", mode="error")
    with pytest.raises(AlpsRunError, match="something went wrong") as e:
        run_alps_job(job, "fulldiag", bin_dir=tmp_path)
    assert "exit status: 3" in str(e.value)


def test_exit_status_is_recorded(tmp_path, job):
    make_application(tmp_path, "fulldiag")
    run = run_alps_job(job, "fulldiag", bin_dir=tmp_path)
    assert run.returncodes == [0]


def test_failure_after_writing_the_results(tmp_path, job):
    """ALPS writes the result files and then dies: it is an error, with a hint."""
    make_application(tmp_path, "dirloop_sse", mode="crash_after_output")
    with pytest.raises(AlpsRunError, match="failed") as e:
        run_alps_job(job, "dirloop_sse", bin_dir=tmp_path)
    assert "exit status: 255" in str(e.value)
    assert "hint:" in str(e.value)
    assert "INITIAL_CUTOFF" in str(e.value)


def test_check_false_accepts_a_non_zero_status(tmp_path, job):
    make_application(tmp_path, "dirloop_sse", mode="crash_after_output")
    run = run_alps_job(job, "dirloop_sse", bin_dir=tmp_path, check=False)
    assert run.returncodes == [255]
    assert len(run.result_files) == 2


def test_other_failures_have_no_hint(tmp_path, job):
    make_application(tmp_path, "fulldiag", mode="error")
    with pytest.raises(AlpsRunError) as e:
        run_alps_job(job, "fulldiag", bin_dir=tmp_path)
    assert "hint:" not in str(e.value)


def test_evaluation_of_tasks(tmp_path, job):
    make_application(tmp_path, "fulldiag")
    make_application(tmp_path, "fulldiag_evaluate", mode="none")
    run = run_alps_job(
        job, "fulldiag", bin_dir=tmp_path, evaluate=["--T_MIN", "0.1", "--T_MAX", "2"]
    )
    first, second = calls(tmp_path / "run")
    assert second["name"] == "fulldiag_evaluate"
    assert second["args"] == [
        "--T_MIN",
        "0.1",
        "--T_MAX",
        "2",
        "job.task1.out.xml",
        "job.task2.out.xml",
    ]
    assert len(run.commands) == 2


def test_evaluation_of_the_job(tmp_path, job):
    make_application(tmp_path, "worm")
    make_application(tmp_path, "worm_evaluate", mode="none")
    run_alps_job(job, "worm", bin_dir=tmp_path, evaluate=[])
    assert calls(tmp_path / "run")[1]["args"] == ["job.out.xml"]
    run_alps_job(job, "worm", bin_dir=tmp_path, evaluate=[], evaluate_on="tasks")
    assert calls(tmp_path / "run")[3]["args"] == [
        "job.task1.out.xml",
        "job.task2.out.xml",
    ]
    with pytest.raises(ValueError, match="evaluate_on"):
        run_alps_job(job, "worm", bin_dir=tmp_path, evaluate=[], evaluate_on="all")


def test_failed_evaluation(tmp_path, job):
    make_application(tmp_path, "fulldiag")
    make_application(tmp_path, "fulldiag_evaluate", mode="error")
    with pytest.raises(AlpsRunError, match="fulldiag_evaluate failed"):
        run_alps_job(job, "fulldiag", bin_dir=tmp_path, evaluate=[])


def test_evaluation_without_the_application(tmp_path, job):
    make_application(tmp_path, "fulldiag")
    with pytest.raises(AlpsRunError, match="fulldiag_evaluate"):
        run_alps_job(job, "fulldiag", bin_dir=tmp_path, evaluate=[])


def test_timeout(tmp_path, job):
    path = tmp_path / "slow"
    path.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    with pytest.raises(AlpsRunError, match="timeout of 0.5"):
        run_alps_job(job, "slow", bin_dir=tmp_path, timeout=0.5)


CHECKSIGN = """#!{python}
import sys
print("ALPS application to check for a sign problem in a quantum model")
print("  copyright (c) 1994-2016 by the ALPS collaboration.")
for line in {lines!r}:
    print(line)
"""


def make_checksign(directory, lines):
    path = directory / "checksign"
    path.write_text(CHECKSIGN.format(python=sys.executable, lines=lines))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_checksign(tmp_path, job):
    make_checksign(tmp_path, ["job.task1.in.xml: OK", "job.task2.in.xml: SIGN PROBLEM"])
    results = run_alps_checksign(job, bin_dir=tmp_path)
    assert [r.sign_problem for r in results] == [False, True]
    assert [r.name for r in results] == ["job.task1.in.xml", "job.task2.in.xml"]
    assert [r.task for r in results] == [0, 0]


def test_checksign_with_numbered_tasks(tmp_path, job):
    make_checksign(tmp_path, ["parms, task 1: OK", "parms, task 2: SIGN PROBLEM"])
    results = run_alps_checksign(job, bin_dir=tmp_path)
    assert [(r.name, r.task, r.sign_problem) for r in results] == [
        ("parms", 1, False),
        ("parms", 2, True),
    ]


def test_checksign_without_verdicts(tmp_path, job):
    make_checksign(tmp_path, ["Cannot find file qalma.models.xml"])
    with pytest.raises(AlpsRunError, match="0 verdicts for 2 tasks") as error:
        run_alps_checksign(job, bin_dir=tmp_path)
    assert "Cannot find file qalma.models.xml" in str(error.value)


def test_warnings_of_alps(tmp_path, job):
    make_application(tmp_path, "dirloop_sse", mode="warn")
    with pytest.warns(AlpsRunWarning, match="sign problem") as record:
        run = run_alps_job(job, "dirloop_sse", bin_dir=tmp_path)
    # Each distinct line is issued once, and a note about the sign problem.
    assert len(record) == 3
    assert "can be wrong" in str(record[-1].message)
    assert len(run.warnings) == 3
    assert run.warnings[0].startswith("Warning: Hamiltonian has a sign problem")


def test_warnings_can_be_silenced(tmp_path, job, recwarn):
    make_application(tmp_path, "dirloop_sse", mode="warn")
    run = run_alps_job(job, "dirloop_sse", bin_dir=tmp_path, warn=False)
    assert not [w for w in recwarn if issubclass(w.category, AlpsRunWarning)]
    assert run.warnings


def test_no_warnings(tmp_path, job, recwarn):
    make_application(tmp_path, "fulldiag")
    run = run_alps_job(job, "fulldiag", bin_dir=tmp_path)
    assert run.warnings == []
    assert not [w for w in recwarn if issubclass(w.category, AlpsRunWarning)]


STALE = [
    "job.out.xml",
    "job.task1.out.xml",
    "job.task1.out.h5",
    "job.task1.out.run1",
    "job.task1.out.run1.h5",
    "job.task2.out.h5",
]


def write_stale_files(directory):
    for name in STALE:
        (directory / name).write_text("stale")


def test_stale_results_are_not_taken_for_new_ones(tmp_path, job):
    """A result file of an earlier run must not hide that this run failed."""
    write_stale_files(tmp_path / "run")
    make_application(tmp_path, "fulldiag", mode="silent_failure")
    with pytest.raises(AlpsRunError, match="did not write"):
        run_alps_job(job, "fulldiag", bin_dir=tmp_path)
    assert not [n for n in STALE if (tmp_path / "run" / n).exists()]


def test_previous_output_of_other_files_is_kept(tmp_path, job):
    keep = ["job.in.xml", "job.task1.in.xml", "job.lattices.xml", "other.task1.out.h5"]
    for name in keep:
        (tmp_path / "run" / name).write_text("keep")
    make_application(tmp_path, "fulldiag")
    run_alps_job(job, "fulldiag", bin_dir=tmp_path)
    assert all((tmp_path / "run" / name).read_text() == "keep" for name in keep)


def test_resume_keeps_the_previous_output(tmp_path, job):
    write_stale_files(tmp_path / "run")
    make_application(tmp_path, "fulldiag", mode="none")
    run = run_alps_job(job, "fulldiag", bin_dir=tmp_path, resume=True)
    assert (tmp_path / "run" / "job.task1.out.run1").read_text() == "stale"
    assert len(run.result_files) == 2
