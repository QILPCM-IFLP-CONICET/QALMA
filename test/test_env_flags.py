"""Tests of the boolean flags read from the environment."""

from test.env_flags import all_tests_enabled, env_flag, heavy_lowlevel_tests_enabled

import pytest

FLAG = "QALMA_TEST_FLAG_FOR_TESTS"


@pytest.mark.parametrize(
    "value", ["0", "false", "False", "FALSE", "no", "off", "", " 0 "]
)
def test_false_values(monkeypatch, value):
    monkeypatch.setenv(FLAG, value)
    assert env_flag(FLAG) is False
    assert env_flag(FLAG, default=True) is False


@pytest.mark.parametrize("value", ["1", "true", "True", "yes", "on", "2"])
def test_true_values(monkeypatch, value):
    monkeypatch.setenv(FLAG, value)
    assert env_flag(FLAG) is True
    assert env_flag(FLAG, default=False) is True


def test_unset_uses_the_default(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert env_flag(FLAG) is False
    assert env_flag(FLAG, default=True) is True


@pytest.mark.parametrize(
    ["function", "name"],
    [
        (all_tests_enabled, "QALMA_ALLTESTS"),
        (heavy_lowlevel_tests_enabled, "QALMA_HEAVY_LOWLEVELTESTS"),
    ],
)
def test_suite_flags(monkeypatch, function, name):
    monkeypatch.delenv(name, raising=False)
    assert function() is False
    for value in ("0", "false", "off", ""):
        monkeypatch.setenv(name, value)
        assert function() is False
    monkeypatch.setenv(name, "1")
    assert function() is True
