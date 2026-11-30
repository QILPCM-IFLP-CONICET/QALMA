"""Pytest plugin of ``benchmark_scaling.py``: writes the progress of the run.

Every test that starts and every test that ends is appended, as a line of
JSON, to the file of the environment variable ``BENCHMARK_SCALING_LOG``, so
the durations are known even if the run is interrupted.
"""

import json
import os
import time

_LOG = os.environ.get("BENCHMARK_SCALING_LOG")


def _write(**record):
    if _LOG:
        with open(_LOG, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")


def pytest_runtest_logstart(nodeid, location):  # pylint: disable=unused-argument
    """A test starts."""
    _write(event="start", nodeid=nodeid, time=time.time())


def pytest_runtest_logreport(report):
    """A phase of a test ended."""
    if report.when == "call" or report.outcome == "failed":
        _write(
            event="done",
            nodeid=report.nodeid,
            when=report.when,
            outcome=report.outcome,
            duration=report.duration,
        )
