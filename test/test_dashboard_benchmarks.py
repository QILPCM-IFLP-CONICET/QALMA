"""Tests of the list of benchmarks of the dashboard (``dashboard_benchmarks.py``)."""

import importlib.util
import os
import pathlib
import subprocess
import sys
from test.dashboard_benchmarks import DASHBOARD, FILES, NODE_IDS

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _registered_files():
    """The test files of the sets of benchmarks of the ``Makefile``."""
    path = ROOT / "tools" / "benchmark_sets.py"
    spec = importlib.util.spec_from_file_location("benchmark_sets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return set(module.read_sets().values())


def test_entries_are_not_repeated():
    """Each benchmark is listed once, with its own series in the dashboard."""
    assert len(set(NODE_IDS)) == len(NODE_IDS)
    assert len(DASHBOARD) >= 3


def test_modules_are_sets_of_benchmarks():
    """The dashboard only uses modules of the sets of the ``Makefile``."""
    assert set(FILES) <= _registered_files()


def test_every_entry_exists():
    """Collecting with the size of the dashboard finds exactly the listed tests.

    A renamed case would otherwise disappear from the dashboard without any
    error, and its history would stop.
    """
    environment = dict(os.environ, BENCHMARKS="1", CHAIN_SIZE="10")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "dashboard",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            *FILES,
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    collected = {line for line in result.stdout.splitlines() if "::" in line}
    assert collected == set(NODE_IDS), result.stdout + result.stderr
