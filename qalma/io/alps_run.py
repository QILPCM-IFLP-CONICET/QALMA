r"""Launcher of the applications of ALPS 2.x.

ALPS 2.x is not a dependency of QALMA: the package of conda-forge (``alps``
2.3.0) needs Python 2.7, so it lives in its own environment (the recipe is in
the section *Installing ALPS 2.x* of the user guide on models), and QALMA only
runs its executables as subprocesses, on the files that
:func:`~qalma.io.alps.export_alps_job` writes, and reads the results back with
:func:`~qalma.io.alps_results.read_alps_results`:

.. code-block:: python

    from qalma import build_system
    from qalma.io.alps import export_alps_job
    from qalma.io.alps_run import run_alps_job

    system = build_system("chain lattice", "spin", L=8, J=1)
    job = export_alps_job(system, "run", "heisenberg", parameters={"temperature": 2.0})
    run = run_alps_job(job, "dirloop_sse", bin_dir="~/.mamba/envs/alps2.3cf/bin")
    energy = run.results()[0]["Energy"]

The directory of the executables is the argument ``bin_dir``, or else the
environment variable ``ALPS_BIN``, or else the ``PATH``.

.. note::

    The applications of ALPS 2.x can fail and still exit with status 0 (for
    instance, if a library file is not found), and they can write a result
    file and then die (for instance, when the cutoff of the expansion of the
    quantum Monte Carlo is reached: ``nnonzero reached the maximum value``,
    exit status 255). Because of that, the launcher checks both: the status
    must be 0 and the result file of each task must be there. Otherwise
    :class:`AlpsRunError` is raised with the output of the application
    (``check=False`` accepts a non zero status).

    The executables run in the directory of the job, because ALPS looks for the
    files named in ``LATTICE_LIBRARY`` and ``MODEL_LIBRARY`` relative to the
    working directory.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import warnings
from dataclasses import dataclass, field
from typing import List, Mapping, Optional, Sequence, Union

from qalma.io.alps import AlpsJob
from qalma.io.alps_results import AlpsResults, read_alps_results

__all__ = [
    "AlpsRun",
    "AlpsRunError",
    "AlpsRunWarning",
    "AlpsSignResult",
    "find_alps_application",
    "run_alps_checksign",
    "run_alps_job",
]

#: Applications whose ``<name>_evaluate`` takes the ``.out.xml`` file of each
#: task. For the others, the evaluation takes the ``.out.xml`` file of the job.
_EVALUATE_ON_TASKS = frozenset({"fulldiag"})


_SIGN_PROBLEM_NOTE = (
    "The Hamiltonian has a sign problem: the results can be wrong and not only "
    "noisy. With EPSILON=0 the sampling may not be ergodic, and then the error "
    "bars are meaningless. Try EPSILON > 0 (for instance 0.05 to 0.2) and "
    "compare the runs (see the Sign observable, AlpsResults.average_sign)."
)


class AlpsRunError(RuntimeError):
    """An application of ALPS 2.x was not found, or did not produce results."""


class AlpsRunWarning(UserWarning):
    """A line ``Warning: ...`` that an application of ALPS 2.x printed."""


def find_alps_application(
    name: str, bin_dir: Union[None, str, os.PathLike] = None
) -> str:
    """Return the path of the executable ``name`` of ALPS 2.x.

    Parameters
    ----------
    name : str
        Name of the application (``"fulldiag"``, ``"dirloop_sse"``, ...).
    bin_dir : str or path, optional
        Directory of the executables. If it is omitted, the environment
        variable ``ALPS_BIN`` is used, and if it is not defined, the
        ``PATH``.

    Raises
    ------
    AlpsRunError
        If the executable is not found.
    """
    directory = bin_dir if bin_dir is not None else os.environ.get("ALPS_BIN")
    if directory:
        directory = os.path.expanduser(os.fspath(directory))
        found = shutil.which(name, path=directory)
        where = f"the directory {directory}"
    else:
        found = shutil.which(name)
        where = "the PATH"
    if found is None:
        raise AlpsRunError(
            f"The application {name!r} of ALPS 2.x was not found in {where}. "
            "Give bin_dir, or set the environment variable ALPS_BIN."
        )
    return found


@dataclass
class AlpsRun:
    """Result of :func:`run_alps_job`."""

    #: The job that was run.
    job: AlpsJob
    #: Path of the executable.
    application: str
    #: The commands that were run, in order (the application and, if asked,
    #: its evaluation).
    commands: List[List[str]] = field(default_factory=list)
    #: Standard output of each command.
    stdout: List[str] = field(default_factory=list)
    #: Standard error of each command.
    stderr: List[str] = field(default_factory=list)
    #: Exit status of each command.
    returncodes: List[int] = field(default_factory=list)
    #: Paths of the result files (``.out.h5``) of the tasks.
    result_files: List[str] = field(default_factory=list)

    def results(self) -> List[AlpsResults]:
        """Read the result files of all the tasks."""
        return [read_alps_results(path) for path in self.result_files]

    @property
    def warnings(self) -> List[str]:
        """The lines ``Warning: ...`` that the applications printed, in order.

        For instance, the quantum Monte Carlo applications warn that the
        Hamiltonian has a sign problem.
        """
        found = []
        for text in [*self.stdout, *self.stderr]:
            for line in text.splitlines():
                if line.lstrip().lower().startswith("warning"):
                    found.append(line.strip())
        return found


#: Messages of ALPS and what to do about them.
_HINTS = (
    (
        "nnonzero reached the maximum value",
        "The cutoff of the expansion of the quantum Monte Carlo was reached. "
        "Give INITIAL_CUTOFF in the parameters of the job (about "
        "4 * number of sites / temperature + 100 worked for Heisenberg "
        "models) and a longer THERMALIZATION.",
    ),
)


def _describe(command: Sequence[str], stdout: str, stderr: str, code: object) -> str:
    text = (
        f"command: {' '.join(command)}\nexit status: {code}\n"
        f"stdout:\n{stdout}\nstderr:\n{stderr}"
    )
    for message, hint in _HINTS:
        if message in stdout or message in stderr:
            text += f"\nhint: {hint}"
    return text


def _run(
    command: List[str],
    directory: str,
    timeout: Optional[float],
    env: Optional[Mapping[str, str]],
) -> "subprocess.CompletedProcess[str]":
    try:
        return subprocess.run(
            command,
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=None if env is None else dict(env),
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        out = error.stdout if isinstance(error.stdout, str) else ""
        err = error.stderr if isinstance(error.stderr, str) else ""
        raise AlpsRunError(
            f"The command exceeded the timeout of {timeout} s.\n"
            + _describe(command, out, err, "timeout")
        ) from error


def run_alps_job(
    job: AlpsJob,
    application: str,
    *,
    bin_dir: Union[None, str, os.PathLike] = None,
    time_limit: Optional[float] = None,
    extra_args: Sequence[str] = (),
    evaluate: Optional[Sequence[str]] = None,
    evaluate_on: Optional[str] = None,
    timeout: Optional[float] = None,
    env: Optional[Mapping[str, str]] = None,
    warn: bool = True,
    resume: bool = False,
    check: bool = True,
) -> AlpsRun:
    """Run an application of ALPS 2.x on a job written by ``export_alps_job``.

    The command is ``<application> --write-xml [-T time_limit] [extra_args]
    <job>.in.xml``, run in the directory of the job. The call blocks until the
    application ends.

    Parameters
    ----------
    job : AlpsJob
        The job, as returned by :func:`qalma.io.alps.export_alps_job`.
    application : str
        Name of the application (``"fulldiag"``, ``"dirloop_sse"``, ...).
    bin_dir : str or path, optional
        Directory of the executables (see :func:`find_alps_application`).
    time_limit : float, optional
        Time limit of the simulation in seconds (the option ``-T`` of the
        applications that use the ALPS scheduler).
    extra_args : sequence of str
        More arguments of the application, before the job file.
    evaluate : sequence of str, optional
        If it is not None, ``<application>_evaluate`` is run after the
        application, with these arguments (``[]`` for none) before the files.
    evaluate_on : {"tasks", "job"}, optional
        Files that the evaluation takes: the ``.out.xml`` of each task, or the
        one of the job. By default, ``"tasks"`` for ``fulldiag`` (see its
        usage) and ``"job"`` for the others.
    timeout : float, optional
        Maximum time of each command, in seconds.
    env : mapping, optional
        Environment of the processes. By default it is inherited.
    warn : bool, default=True
        If True, each line ``Warning: ...`` that the application printed is
        issued as an :class:`AlpsRunWarning` (for instance, that the
        Hamiltonian has a sign problem), see :attr:`AlpsRun.warnings`.
    resume : bool, default=False
        By default the files that a previous run of the same job left in its
        directory (``<job>.out.xml``, ``<job>.task<i>.out.*``, which include
        the checkpoints ``.run*``) are removed before running. Otherwise a
        stale result file could be taken for the result of this run, and ALPS
        resumes from the checkpoints it finds. With ``resume=True`` they are
        kept, to continue a run.
    check : bool, default=True
        If True, a non zero exit status of the application is an error, even if
        the result files are there (ALPS writes them before some failures).
        With ``check=False`` the status is only recorded in
        :attr:`AlpsRun.returncodes`.

    Returns
    -------
    AlpsRun
        The commands and their output, and the result files of the tasks.

    Raises
    ------
    AlpsRunError
        If an executable is not found, a command times out, the application
        exits with a non zero status (``check=True``), or a task has no result
        file after the run.
    """
    executable = find_alps_application(application, bin_dir)
    directory = job.directory
    command = [executable, "--write-xml"]
    if time_limit is not None:
        command += ["-T", str(time_limit)]
    command += [*extra_args, os.path.basename(job.job_file)]

    run = AlpsRun(job=job, application=executable)
    if not resume:
        _remove_previous_output(job)
    completed = _run(command, directory, timeout, env)
    run.commands.append(command)
    run.stdout.append(completed.stdout)
    run.stderr.append(completed.stderr)
    run.returncodes.append(completed.returncode)

    if check and completed.returncode != 0:
        raise AlpsRunError(
            f"{application} failed.\n"
            + _describe(
                command, completed.stdout, completed.stderr, completed.returncode
            )
        )

    expected = [
        os.path.join(directory, f"{job.name}.task{number}.out.h5")
        for number in range(1, len(job.task_files) + 1)
    ]
    missing = [path for path in expected if not os.path.exists(path)]
    if missing:
        raise AlpsRunError(
            f"{application} did not write {', '.join(missing)}.\n"
            + _describe(
                command, completed.stdout, completed.stderr, completed.returncode
            )
        )
    run.result_files = expected

    if evaluate is not None:
        _evaluate(run, application, list(evaluate), evaluate_on, bin_dir, timeout, env)
    if warn:
        lines = list(dict.fromkeys(run.warnings))
        for line in lines:
            warnings.warn(f"{application}: {line}", AlpsRunWarning, stacklevel=2)
        if any("sign problem" in line for line in lines):
            warnings.warn(_SIGN_PROBLEM_NOTE, AlpsRunWarning, stacklevel=2)
    return run


def _remove_previous_output(job: AlpsJob) -> None:
    """Remove the output files (and checkpoints) that earlier runs of ``job`` left."""
    stem = os.path.join(glob.escape(job.directory), glob.escape(job.name))
    for pattern in (f"{stem}.out.*", f"{stem}.task*.out.*"):
        for path in glob.glob(pattern):
            if os.path.isfile(path):
                os.remove(path)


def _evaluate(
    run: AlpsRun,
    application: str,
    arguments: List[str],
    evaluate_on: Optional[str],
    bin_dir: Union[None, str, os.PathLike],
    timeout: Optional[float],
    env: Optional[Mapping[str, str]],
) -> None:
    """Run ``<application>_evaluate`` on the output of the job."""
    mode = evaluate_on or ("tasks" if application in _EVALUATE_ON_TASKS else "job")
    if mode not in ("tasks", "job"):
        raise ValueError(f"evaluate_on must be 'tasks' or 'job'. Got {evaluate_on!r}.")
    job = run.job
    executable = find_alps_application(f"{application}_evaluate", bin_dir)
    if mode == "tasks":
        files = [
            f"{job.name}.task{number}.out.xml"
            for number in range(1, len(job.task_files) + 1)
        ]
    else:
        files = [f"{job.name}.out.xml"]
    command = [executable, *arguments, *files]
    completed = _run(command, job.directory, timeout, env)
    run.commands.append(command)
    run.stdout.append(completed.stdout)
    run.stderr.append(completed.stderr)
    if completed.returncode != 0:
        raise AlpsRunError(
            f"{application}_evaluate failed.\n"
            + _describe(
                command, completed.stdout, completed.stderr, completed.returncode
            )
        )


@dataclass(frozen=True)
class AlpsSignResult:
    """Verdict of ``checksign`` on a task of a job."""

    #: File that was checked (the input file of the task).
    name: str
    #: Number of the task (0 if the file has a single set of parameters).
    task: int
    #: True if ALPS reports ``SIGN PROBLEM``.
    sign_problem: bool


_CHECKSIGN_LINE = re.compile(
    r"^(?P<name>.+?)(?:, task (?P<task>\d+))?: (?P<verdict>OK|SIGN PROBLEM)$"
)


def run_alps_checksign(
    job: AlpsJob,
    *,
    bin_dir: Union[None, str, os.PathLike] = None,
    timeout: Optional[float] = None,
    env: Optional[Mapping[str, str]] = None,
) -> List[AlpsSignResult]:
    """Run ``checksign`` of ALPS 2.x on the tasks of a job.

    ``checksign`` is the check for a sign problem that the quantum Monte Carlo
    applications need. For the same check without ALPS, on the Hamiltonian of
    a QALMA system, see :func:`qalma.io.alps_sign.check_sign_problem`.

    Parameters
    ----------
    job : AlpsJob
        The job, as returned by :func:`qalma.io.alps.export_alps_job`.
    bin_dir, timeout, env
        As in :func:`run_alps_job`.

    Returns
    -------
    list of AlpsSignResult
        One per task, in the order of ``checksign``.

    Raises
    ------
    AlpsRunError
        If ``checksign`` is not found, or its output has no verdict (for
        instance because it could not read a library).
    """
    executable = find_alps_application("checksign", bin_dir)
    command = [executable, os.path.basename(job.job_file)]
    completed = _run(command, job.directory, timeout, env)
    results = []
    for line in completed.stdout.splitlines():
        match = _CHECKSIGN_LINE.match(line.strip())
        if match:
            results.append(
                AlpsSignResult(
                    name=match["name"],
                    task=int(match["task"] or 0),
                    sign_problem=match["verdict"] == "SIGN PROBLEM",
                )
            )
    if len(results) != len(job.task_files):
        raise AlpsRunError(
            f"checksign gave {len(results)} verdicts for {len(job.task_files)} tasks.\n"
            + _describe(
                command, completed.stdout, completed.stderr, completed.returncode
            )
        )
    return results
