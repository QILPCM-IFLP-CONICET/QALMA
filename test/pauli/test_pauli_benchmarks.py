"""Benchmarks of the Pauli operators: sums, strings and tensor products.

What is measured
    The arithmetic of ``PauliSumOperator`` (``mul``, ``commutator``,
    ``anticommutator``, ``add``), its ``partial_trace``, ``expect_product``
    and ``to_qutip`` on a block; the products and the commutators of
    ``PauliStringOperator``; ``tensor_product`` of ``TensorProductOperator``;
    and the simplification of a sum that mixes Pauli strings, tensor products
    and local operators (``pauli_simplify``).

Inputs
    Over the chain of ``CHAIN_SIZE`` sites (two-level sites): the Heisenberg
    chain with a field (``heisenberg``, ``4 * CHAIN_SIZE - 3`` strings), and
    random sums of strings of weight four with 300 and 1500 terms (a fixed
    seed). The products of two sums of ``m`` strings take ``m**2`` products of
    strings, so the second one is the case for the scaling of the algorithm.
    ``to_qutip`` is measured on a sum of 4095 strings on the first six sites
    (the dense block does not depend on the chain). The operations on single
    strings and tensor products take a few microseconds, so each call of the
    benchmark applies them to a list of ``BATCH`` pairs. The inputs are built
    the first time that a test uses them.

How
    The operators cache their results, so each round receives copies (see
    ``cold``). The inputs are built here, from a fixed seed, so they do not
    share objects with other tests. ``simplify``, ``dag`` and ``tr`` of a sum
    are not measured: they act on the arrays and take less than 0.1 ms, and
    ``norm`` is the dense norm of the whole system.
"""

import functools
from test.benchmark_utils import (  # noqa: F401
    BENCHMARKS,
    case,
    cold,
    run_benchmark,
    test_reference_benchmark,
)
from test.helper import SITES, SYSTEM

import numpy as np
import pytest

from qalma.operators import (
    LocalOperator,
    PauliStringOperator,
    PauliSumOperator,
    SumOperator,
    TensorProductOperator,
)
from qalma.operators.pauli import commutator_pauli
from qalma.operators.tensor_product import tensor_product

#: Seed of the random inputs.
SEED = 20261202

#: Weight of the random strings.
WEIGHT = min(4, len(SITES))

#: Number of operations in the benchmarks of single strings.
BATCH = 1000

#: Sites of the block of ``to_qutip``, and the sites of the sums for it.
BLOCK_SITES = min(6, len(SITES))

#: Names of the sums.
SUMS = ("heisenberg", "random-300", "random-1500")

#: Pairs of sums for the arithmetic: ``(first, second)``.
SUM_PAIRS = (
    ("heisenberg", "heisenberg"),
    ("heisenberg", "random-300"),
    ("random-300", "random-300"),
    ("random-1500", "random-1500"),
)

#: Methods that take another sum: name -> function.
ARITHMETIC = {
    "mul": lambda a, b: a.mul(b),
    "commutator": lambda a, b: a.commutator(b),
    "anticommutator": lambda a, b: a.anticommutator(b),
    "add": lambda a, b: a.add(b),
}

#: Methods that take only the sum, with the sums where they are measured.
PAIR_OF_SITES = frozenset(SITES[:4])
METHODS = {
    "partial_trace": lambda op: op.partial_trace(PAIR_OF_SITES),
    "expect_product": lambda op: op.expect_product(
        {site: np.eye(2) / 2 for site in SITES}
    ),
}

#: Combinations of function of strings and tensor products.
STRING_FUNCTIONS = ("mul", "commutator", "commutes_with")


def _random_codes(rng, count, weight):
    codes = []
    num_sites = len(SITES)
    for _ in range(count):
        local = np.zeros(num_sites, dtype=int)
        positions = rng.choice(num_sites, weight, replace=False)
        local[positions] = rng.integers(1, 4, weight)
        codes.append(sum(int(c) << (2 * k) for k, c in enumerate(local)))
    return codes


@functools.lru_cache(maxsize=None)
def pauli_sum(name: str) -> PauliSumOperator:
    """The sum ``name``. A template: tests must run on a copy."""
    num_sites = len(SITES)
    if name == "heisenberg":
        codes, coeffs = [], []
        for k in range(num_sites - 1):
            for pauli in (1, 2, 3):
                codes.append((pauli << (2 * k)) | (pauli << (2 * (k + 1))))
                coeffs.append(1.0)
        for k in range(num_sites):
            codes.append(1 << (2 * k))
            coeffs.append(0.5)
        return PauliSumOperator(codes, coeffs, SYSTEM)
    if name == "block":
        # All the strings of the first ``BLOCK_SITES`` sites, but the identity.
        rng = np.random.default_rng(SEED)
        codes = list(range(1, 4**BLOCK_SITES))
        coeffs = rng.normal(size=len(codes)) + 1j * rng.normal(size=len(codes))
        return PauliSumOperator(codes, coeffs, SYSTEM)
    count = int(name.split("-")[1])
    rng = np.random.default_rng(SEED + count)
    codes = _random_codes(rng, count, WEIGHT)
    coeffs = rng.normal(size=count) + 1j * rng.normal(size=count)
    return PauliSumOperator(codes, coeffs, SYSTEM)


@functools.lru_cache(maxsize=None)
def pauli_strings() -> tuple:
    """Two lists of ``BATCH`` strings of weight ``WEIGHT``. Templates."""
    rng = np.random.default_rng(SEED + 1)
    first = tuple(
        PauliStringOperator(code, 1.0, SYSTEM)
        for code in _random_codes(rng, BATCH, WEIGHT)
    )
    second = tuple(
        PauliStringOperator(code, 1.0, SYSTEM)
        for code in _random_codes(rng, BATCH, WEIGHT)
    )
    return first, second


@functools.lru_cache(maxsize=None)
def tensor_products() -> tuple:
    """Two lists of ``BATCH // 2`` tensor products, whose products stay
    tensor products: a Pauli part of two sites and a local factor."""
    rng = np.random.default_rng(SEED + 2)
    num_sites = len(SITES)
    count = BATCH // 2

    def build(pauli_sites, local_site):
        code = 0
        for pauli, site in zip(rng.integers(1, 4, len(pauli_sites)), pauli_sites):
            code |= int(pauli) << (2 * site)
        matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        return TensorProductOperator(code, {SITES[local_site]: matrix}, 0.7, SYSTEM)

    # In both lists, the Pauli part is on the even sites and the local factor
    # on an odd site, so the Pauli part of each operand never meets the local
    # factors of the other one (and the local factors are multiplied).
    evens = [k for k in range(num_sites) if k % 2 == 0]
    odds = [k for k in range(num_sites) if k % 2 == 1]
    first = tuple(
        build(rng.choice(evens, 2, replace=False), int(rng.choice(odds)))
        for _ in range(count)
    )
    second = tuple(
        build(rng.choice(evens, 2, replace=False), int(rng.choice(odds)))
        for _ in range(count)
    )
    return first, second


@functools.lru_cache(maxsize=None)
def mixed_sum(repeats: int) -> SumOperator:
    """A sum of Pauli strings, tensor products and local operators, with
    repeated terms. A template."""
    rng = np.random.default_rng(SEED + 3)
    num_sites = len(SITES)
    matrices = [
        rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(5)
    ]
    terms = []
    for repeat in range(repeats):
        for k in range(num_sites - 1):
            for pauli in (1, 2, 3):
                terms.append(
                    PauliStringOperator(
                        {SITES[k]: pauli, SITES[k + 1]: pauli}, 1.0, SYSTEM
                    )
                )
            terms.append(
                TensorProductOperator(
                    1 << (2 * k),
                    {SITES[(k + 3) % num_sites]: matrices[repeat % 5]},
                    0.3,
                    SYSTEM,
                )
                if (k + 3) % num_sites != k
                else PauliStringOperator({SITES[k]: 1}, 0.3, SYSTEM)
            )
            terms.append(LocalOperator(SITES[k], matrices[(repeat + k) % 5], SYSTEM))
    return SumOperator(tuple(terms), SYSTEM)


MIXED_REPEATS = 8

if BENCHMARKS:
    ARITHMETIC_CASES = [
        case(method, first, second)
        for method in ARITHMETIC
        for first, second in SUM_PAIRS
    ]
    METHOD_CASES = [
        case(method, name)
        for method in METHODS
        for name in ("heisenberg", "random-1500")
    ] + [case("to_qutip_block", "block")]
    STRING_CASES = [case(function) for function in STRING_FUNCTIONS]
else:
    ARITHMETIC_CASES = []
    METHOD_CASES = []
    STRING_CASES = []


def _all_methods():
    methods = dict(METHODS)
    methods["to_qutip_block"] = lambda op: op.to_qutip(tuple(SITES[:BLOCK_SITES]))
    return methods


@pytest.mark.skipif(not BENCHMARKS, reason="the inputs are built only for benchmarks")
def test_pauli_inputs_are_not_trivial():
    """The operations of the benchmarks produce operators with many terms, and
    the mixed sum has terms that merge."""
    first, second = pauli_sum("random-300"), pauli_sum("heisenberg")
    assert first.mul(second).num_terms() > 1
    assert first.commutator(second).num_terms() > 1
    mixed = mixed_sum(MIXED_REPEATS)
    simplified = mixed.simplify()
    assert len(simplified.terms) < len(mixed.terms) // 2


@pytest.mark.benchmark(group="bench_pauli")
@pytest.mark.parametrize(["method", "first", "second"], ARITHMETIC_CASES)
def test_pauli_sum_arithmetic_benchmark(benchmark, method, first, second):
    function = ARITHMETIC[method]
    run_benchmark(
        benchmark,
        function,
        setup=cold(pauli_sum(first), pauli_sum(second)),
    )


@pytest.mark.benchmark(group="bench_pauli")
@pytest.mark.parametrize(["method", "name"], METHOD_CASES)
def test_pauli_sum_methods_benchmark(benchmark, method, name):
    function = _all_methods()[method]
    run_benchmark(benchmark, function, setup=cold(pauli_sum(name)))


def _string_batch(function):
    if function == "mul":
        return lambda firsts, seconds: [a * b for a, b in zip(firsts, seconds)]
    if function == "commutator":
        return lambda firsts, seconds: [
            commutator_pauli(a, b) for a, b in zip(firsts, seconds)
        ]
    return lambda firsts, seconds: [a.commutes_with(b) for a, b in zip(firsts, seconds)]


@pytest.mark.benchmark(group="bench_pauli")
@pytest.mark.parametrize("function", STRING_CASES)
def test_pauli_string_benchmark(benchmark, function):
    """Each call applies the function to ``BATCH`` pairs of strings."""
    firsts, seconds = pauli_strings()
    run_benchmark(
        benchmark,
        _string_batch(function),
        setup=cold(firsts, seconds),
    )


@pytest.mark.benchmark(group="bench_pauli")
def test_tensor_product_benchmark(benchmark):
    """Each call multiplies ``BATCH // 2`` pairs of tensor products."""
    firsts, seconds = tensor_products()
    run_benchmark(
        benchmark,
        lambda firsts, seconds: [tensor_product(a, b) for a, b in zip(firsts, seconds)],
        setup=cold(firsts, seconds),
    )


@pytest.mark.benchmark(group="bench_pauli")
def test_pauli_simplify_benchmark(benchmark):
    """Simplify a sum of strings, tensor products and local operators."""
    run_benchmark(
        benchmark,
        lambda operator: operator.simplify(),
        setup=cold(mixed_sum(MIXED_REPEATS)),
    )
