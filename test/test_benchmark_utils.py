"""Tests of the tools of ``test/benchmark_utils.py``.

They do not need ``pytest-benchmark``: the fixture is replaced by a fake with
the same ``pedantic`` interface, and the clock by a fake that the benchmarked
functions advance, so the tests are deterministic and instantaneous.
"""

import copy
import test.benchmark_utils as bu
from test.benchmark_utils import benchmarks_enabled, case, cold, run_benchmark

import pytest


class FakeClock:
    """A clock that moves only when a function says how long it lasts."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeBenchmark:
    """The ``pedantic`` interface of the ``benchmark`` fixture."""

    def __init__(self, disabled=False):
        self.disabled = disabled
        self.rounds = None
        self.iterations = None
        self.warmup_rounds = None
        self.used_setup = False

    def pedantic(
        self,
        target,
        args=(),
        kwargs=None,
        setup=None,
        rounds=1,
        warmup_rounds=0,
        iterations=1,
    ):  # pylint: disable=too-many-arguments
        """Run like the plugin: ``setup`` before every round."""
        if setup is not None and iterations != 1:
            raise ValueError("Can't use more than 1 `iterations` with `setup`")
        self.rounds, self.iterations = rounds, iterations
        self.warmup_rounds = warmup_rounds
        self.used_setup = setup is not None
        kwargs = kwargs or {}
        result = None
        for _ in range(warmup_rounds + rounds):
            if setup is not None:
                args, kwargs = setup()
            for _ in range(iterations):
                result = target(*args, **kwargs)
        return result


@pytest.fixture(name="clock")
def fixture_clock(monkeypatch):
    """Replace the clock of ``benchmark_utils``."""
    fake = FakeClock()
    monkeypatch.setattr(bu.time, "perf_counter", fake)
    return fake


def timed(clock, seconds, calls):
    """A function that lasts ``seconds`` and counts its calls."""

    def func(*_args):
        calls.append(1)
        clock.now += seconds
        return "result"

    return func


@pytest.mark.parametrize(
    ["value", "expected"],
    [
        ("", False),
        ("0", False),
        ("false", False),
        (" No ", False),
        ("OFF", False),
        ("1", True),
        ("true", True),
        ("yes", True),
        ("anything", True),
    ],
)
def test_benchmarks_enabled(monkeypatch, value, expected):
    """``BENCHMARKS=0`` and the like disable the benchmarks."""
    monkeypatch.setenv("BENCHMARKS", value)
    assert benchmarks_enabled() is expected


def test_benchmarks_disabled_if_unset(monkeypatch):
    """Without the variable, the benchmarks are disabled."""
    monkeypatch.delenv("BENCHMARKS", raising=False)
    assert benchmarks_enabled() is False


@pytest.mark.parametrize(
    ["value", "expected"],
    [("0.5", 0.5), ("0", 0.0), ("-3", 0.0), ("junk", 0.02), (None, 0.02)],
)
def test_min_total_time_from_environment(monkeypatch, value, expected):
    """``BENCHMARK_MIN_TIME`` is parsed, with 0.02 s as default."""
    if value is None:
        monkeypatch.delenv("BENCHMARK_MIN_TIME", raising=False)
    else:
        monkeypatch.setenv("BENCHMARK_MIN_TIME", value)
    assert bu._min_total_time() == expected  # pylint: disable=protected-access


@pytest.mark.parametrize(
    ["seconds", "iterations", "rounds"],
    [
        # fast: repeated until a round lasts 1 ms, then rounds to add 20 ms
        (1.0e-6, 1000, 20),
        (1.0e-5, 100, 20),
        # as long as a round: one call per round, rounds to add 20 ms
        (3.0e-3, 1, 7),
        # long: the minimum number of rounds
        (6.0e-2, 1, 3),
    ],
)
def test_run_benchmark_without_setup(clock, seconds, iterations, rounds):
    """Fast functions are repeated, and short benchmarks get more rounds."""
    calls = []
    benchmark = FakeBenchmark()
    result = run_benchmark(benchmark, timed(clock, seconds, calls), min_total_time=0.02)
    assert result == "result"
    assert (benchmark.iterations, benchmark.rounds) == (iterations, rounds)
    assert benchmark.warmup_rounds == 0
    # the probe is the only call that is not in a round
    assert len(calls) == 1 + iterations * rounds


def test_run_benchmark_minimum_rounds_and_total_time(clock):
    """The rounds are at least ``rounds``, and ``0`` disables the extra ones."""
    benchmark = FakeBenchmark()
    run_benchmark(benchmark, timed(clock, 3.0e-3, []), rounds=3, min_total_time=0.0)
    assert benchmark.rounds == 3
    run_benchmark(benchmark, timed(clock, 3.0e-3, []), rounds=12, min_total_time=0.02)
    assert benchmark.rounds == 12


def test_run_benchmark_max_rounds(clock):
    """The extra rounds are limited."""
    benchmark = FakeBenchmark()
    run_benchmark(
        benchmark, timed(clock, 1.0e-3, []), min_total_time=10.0, max_rounds=9
    )
    assert benchmark.rounds == 9


def test_run_benchmark_default_total_time(clock, monkeypatch):
    """The default total time is ``MIN_TOTAL_TIME``."""
    monkeypatch.setattr(bu, "MIN_TOTAL_TIME", 0.01)
    benchmark = FakeBenchmark()
    run_benchmark(benchmark, timed(clock, 2.0e-3, []))
    assert benchmark.rounds == 5


def test_run_benchmark_with_setup(clock):
    """With ``setup``, each round runs once with new arguments."""
    setups = []
    seen = []

    def setup():
        setups.append(1)
        return ([0],)

    def func(items):
        clock.now += 1.0e-5
        items.append(1)
        seen.append(len(items))
        return len(items)

    benchmark = FakeBenchmark()
    result = run_benchmark(benchmark, func, setup=setup, min_total_time=0.02)
    assert benchmark.used_setup
    assert benchmark.iterations == 1
    assert benchmark.rounds == 30  # capped: 10 us calls would need 2000
    assert result == 2  # a new list in every round
    assert set(seen) == {2}
    assert len(setups) == 1 + 30  # the probe, and every round


def test_run_benchmark_disabled(clock):
    """If the benchmarks are disabled, the function runs once."""
    calls = []
    benchmark = FakeBenchmark(disabled=True)
    assert run_benchmark(benchmark, timed(clock, 1.0e-6, calls)) == "result"
    assert len(calls) == 1
    assert (benchmark.rounds, benchmark.iterations) == (1, 1)

    setups = []
    benchmark = FakeBenchmark(disabled=True)
    run_benchmark(
        benchmark,
        timed(clock, 1.0e-6, calls),
        setup=lambda: setups.append(1) or (),
    )
    assert len(setups) == 1 and benchmark.used_setup


def test_cold_gives_independent_copies():
    """``cold`` copies the templates on every call and leaves them intact."""
    template_list, template_dict = [1, [2]], {"x": [3]}
    setup = cold(template_list, template_dict)
    first = setup()
    second = setup()
    for copies in (first, second):
        assert copies[0] == template_list and copies[0] is not template_list
        assert copies[1] == template_dict and copies[1] is not template_dict
        assert copies[0][1] is not template_list[1]  # deep
    first[0][1].append("changed")
    assert second[0] == [1, [2]] and template_list == [1, [2]]


def test_cold_does_not_carry_the_state_of_the_copied_object():
    """A copy of a snapshot is as cold as the snapshot, however the original is used."""

    class Cached:
        """An object that caches its result."""

        def __init__(self):
            self.cache = None

        def compute(self):
            """Compute once."""
            if self.cache is None:
                self.cache = 42
            return self.cache

    original = Cached()
    snapshot = copy.deepcopy(original)
    original.compute()
    (fresh,) = cold(snapshot)()
    assert original.cache == 42
    assert snapshot.cache is None and fresh.cache is None


def test_case_has_an_explicit_identifier_made_of_the_values():
    marked = case("Hamiltonian", "None", 3)
    assert marked.values == ("Hamiltonian", "None", 3)
    assert marked.id == "Hamiltonian-None-3"
