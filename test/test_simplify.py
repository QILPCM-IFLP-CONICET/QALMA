"""Basic unit test."""

from functools import reduce

import pytest

from qalma.operators import (
    BlockOperator,
    LocalOperator,
    OneBodyOperator,
    Operator,
    ProductOperator,
    ScalarOperator,
    SumOperator,
)
from qalma.operators.quadratic import QuadraticFormOperator
from qalma.operators.simplify import group_terms_by_blocks
from qalma.operators.states import GibbsDensityOperator, GibbsProductDensityOperator

from .helper import FULL_TEST_CASES, check_operator_equality


def union_set(set_list):
    """Union of a list of sets."""
    return reduce(lambda x, y: x.union(y), set_list, set())


def compute_size(operator: Operator):
    """Compute the initial number of qutip operators needed to store
    operator.
    """
    if isinstance(operator, ScalarOperator):
        return 0
    if isinstance(operator, LocalOperator):
        return 1
    if isinstance(operator, ProductOperator):
        return len(operator.site_factors)
    if isinstance(operator, SumOperator):
        return sum(compute_size(term) for term in operator.terms)
    if isinstance(operator, BlockOperator):
        return 1
    if isinstance(operator, QuadraticFormOperator):
        return sum(compute_size(term) for term in operator.basis)
    if isinstance(operator, GibbsProductDensityOperator):
        return len(operator.k_by_site)
    if isinstance(operator, GibbsDensityOperator):
        return compute_size(operator.k)
    raise ValueError(f"Unknown kind of operator {type(operator)}")


@pytest.mark.parametrize(["key", "operator"], list(FULL_TEST_CASES.items()))
def test_simplify(key, operator):
    """Test simplify operators."""
    print("* check", key)
    simplify1 = operator.simplify()
    assert check_operator_equality(operator, simplify1, 1e-8), (
        "Simplify changed the value of the operator."
        f"{type(operator)}\n{operator.to_qutip()}->\n"
        f"{type(simplify1)}\n{simplify1.to_qutip()}\n."
        f"\nDelta: \n{(simplify1-operator).to_qutip()}\n."
    )
    try:
        cases_dict = {
            "square": operator * operator,
            "sum": operator + operator,
            "double": 2 * operator,
        }
    except ValueError:
        return

    for arith_op, op_test in cases_dict.items():
        passed = True
        initial_size = compute_size(op_test)
        print("    checking with ", arith_op, " which produced", type(op_test))
        type_operand = type(op_test)
        simplify1 = op_test.simplify()
        assert check_operator_equality(op_test, simplify1, 1e-6), (
            f"{arith_op} changed after .simplify():\n"
            f"{type(op_test)}\n{op_test.to_qutip()}->\n"
            f"{type(simplify1)}\n{simplify1.to_qutip()}\n."
        )
        simplify2 = simplify1.simplify()
        print("simplify() is", simplify1.simplify.__code__)
        assert simplify1 is simplify2, "the result of simplify must be a fixed point."

        print("        checking properties")
        # assert op_test.isherm == simplify1.isherm,
        # "hermiticity should be preserved"
        if not (simplify1.isdiagonal or not op_test.isdiagonal):
            print("      diagonality should be preserved")
            passed = False
            continue
        else:
            print("     OK. Diagonality preserved.")

        print("        checking that indeed the expression was simplified")
        if isinstance(op_test, SumOperator):
            print(
                "  sum operator: check that the number of terms it not larger than the original"
            )
            if isinstance(simplify1, SumOperator):
                final_size = compute_size(simplify1)
                print("                - final size of the operator:", final_size)
                if not (initial_size >= final_size):
                    print(
                        "we should get less terms, not more ",
                        f"({initial_size} < {final_size}).",
                    )
                    passed = False
                    continue
                print("     OK")
            else:
                if not isinstance(
                    simplify1,
                    (
                        type_operand,
                        ScalarOperator,
                        LocalOperator,
                        ProductOperator,
                        BlockOperator,
                    ),
                ):
                    print("   resulting type is not valid ", f"({type(simplify1)})")
                    passed = False
                    continue
                print("OK")
        assert passed, "there were errors in simplificacion."


def test_sum_as_blocks():
    print("Sum as blocks")
    for key, operator in FULL_TEST_CASES.items():
        print(f"   checking {key}")
        operator_sab = group_terms_by_blocks(
            operator, fn=lambda x: x.to_qutip_operator()
        )
        if operator_sab is operator:
            continue
        assert check_operator_equality(operator_sab, operator)
        if not isinstance(operator_sab, SumOperator):
            continue

        origin_acts_over = operator.acts_over()
        new_acts_over = operator_sab.acts_over()
        assert (
            site in origin_acts_over for site in new_acts_over
        ), "new acts_over must be a subset of the original"

        if isinstance(operator_sab, OneBodyOperator):
            assert len(operator_sab.terms) > 1, "Should have more than a single term"
            assert len(operator_sab.terms) == len(
                union_set(term.acts_over() for term in operator_sab.terms)
            ), "each term should act over a different site"
        else:  # Proper sum operator
            block_terms = [term.acts_over() for term in operator_sab.terms]
            assert (
                len([block for block in block_terms if block and len(block) < 2]) < 2
            ), (
                "If more than a single LocalOperator term is present, "
                "should be inside a OneBodyOperator term"
            )
            visited = []
            for block in block_terms:
                assert (
                    block not in visited
                ), f"{block} is associated to more than a term"
                visited.append(block)


def _reference_sum_as_qobj(terms, block):
    """The sum of products as a Qobj, built term by term (the original way)."""
    return sum(term.to_qutip_operator().to_qutip(block) for term in terms)


@pytest.mark.parametrize("local_spin", [None, 1])
@pytest.mark.parametrize("block_size", [2, 3, 4])
def test_sum_products_as_qobj_matches_term_by_term(local_spin, block_size):
    """The dense Kronecker sum is the sum of the Qobj of each term."""
    # pylint: disable=import-outside-toplevel
    import numpy as np

    from qalma import build_system
    from qalma.operators import ProductOperator
    from qalma.operators.simplify import _sum_products_as_qobj

    options = {} if local_spin is None else {"local_S": local_spin}
    system = build_system("open chain lattice", "spin", L=5, J=1.0, **options)
    sites = tuple(system.sites)
    block = tuple(sorted(sites[:block_size]))
    rng = np.random.default_rng(block_size)
    labels = ("Sx", "Sy", "Sz")
    terms = []
    for _ in range(6):
        order = list(rng.permutation(block))  # the sites are not in block order
        factors = {
            site: system.site_operator(labels[rng.integers(3)], site).to_qutip((site,))
            for site in order
        }
        prefactor = complex(rng.normal(), rng.normal())
        terms.append(
            ProductOperator(
                {site: factor.full() for site, factor in factors.items()},
                prefactor,
                system,
            )
        )
    result = _sum_products_as_qobj(system, block, terms)
    expected = _reference_sum_as_qobj(terms, block)
    assert result.dims == expected.dims
    assert np.abs(result.full() - expected.full()).max() < 1e-12


def test_sum_products_as_qobj_keeps_the_blocks_of_the_terms(monkeypatch):
    """The dense matrix of a term is built once for each block, so the
    algorithms that simplify many sums that share terms do not repeat it."""
    # pylint: disable=import-outside-toplevel
    import numpy as np

    import qalma.operators.simplify as simplify_module
    from qalma import build_system
    from qalma.operators import ProductOperator
    from qalma.operators.simplify import _sum_products_as_qobj

    system = build_system("open chain lattice", "spin", L=4, J=1.0)
    sites = tuple(sorted(system.sites))
    block = sites[:3]
    terms = [
        system.site_operator(a, sites[0]) * system.site_operator(b, sites[2])
        for a, b in (("Sx", "Sz"), ("Sy", "Sy"), ("Sz", "Sx"))
    ]
    assert all(isinstance(term, ProductOperator) for term in terms)
    first = _sum_products_as_qobj(system, block, terms)

    calls = []
    original = np.kron
    monkeypatch.setattr(
        simplify_module.np, "kron", lambda *args: (calls.append(1), original(*args))[1]
    )
    second = _sum_products_as_qobj(system, block, terms)
    assert not calls, "the products were built again"
    assert np.abs(first.full() - second.full()).max() == 0


@pytest.mark.parametrize(
    ["shape_a", "shape_b"],
    [
        ((2, 2), (2, 2)),
        ((4, 4), (2, 2)),
        ((3, 3), (5, 5)),
        ((2, 3), (4, 1)),
        ((1, 1), (3, 3)),
    ],
)
@pytest.mark.parametrize("is_complex", [False, True])
def test_dense_kron_matches_numpy(shape_a, shape_b, is_complex):
    """``dense_kron`` is ``numpy.kron`` of two matrices (shape and dtype)."""
    # pylint: disable=import-outside-toplevel
    import numpy as np

    from qalma.operators.utils import dense_kron

    rng = np.random.default_rng(0)

    def matrix(shape):
        values = rng.normal(size=shape)
        return values + 1j * rng.normal(size=shape) if is_complex else values

    first, second = matrix(shape_a), matrix(shape_b)
    result, expected = dense_kron(first, second), np.kron(first, second)
    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    assert np.abs(result - expected).max() < 1e-14


def test_dense_kron_other_shapes_use_numpy():
    """Arguments that are not matrices are handled as ``numpy.kron`` does."""
    # pylint: disable=import-outside-toplevel
    import numpy as np

    from qalma.operators.utils import dense_kron

    vec, mat = np.arange(3.0), np.eye(2)
    assert np.array_equal(dense_kron(vec, mat), np.kron(vec, mat))
    assert np.array_equal(dense_kron(2.0, mat), np.kron(2.0, mat))


def test_term_as_dense_does_not_use_numpy_kron(monkeypatch):
    """The dense matrix of a product over its block is built without
    ``numpy.kron`` (the Python overhead of its small calls dominated the
    simplification of sums of products) and agrees with the Kronecker
    product of its factors."""
    # pylint: disable=import-outside-toplevel
    import numpy as np

    from qalma import build_system
    from qalma.operators.simplify import _term_as_dense

    system = build_system("open chain lattice", "spin", L=4, J=1.0)
    sites = tuple(sorted(system.sites))
    term = (
        2.0
        * system.site_operator("Sx", sites[0])
        * system.site_operator("Sz", sites[2])
    )
    block = sites[:3]
    dims = {site: 2 for site in sites}
    expected = (
        np.kron(
            np.kron(
                system.site_operator("Sx", sites[0]).to_qutip((sites[0],)).full(),
                np.eye(2),
            ),
            system.site_operator("Sz", sites[2]).to_qutip((sites[2],)).full(),
        )
        * 2.0
    )

    def fail(*args, **kwargs):
        raise AssertionError("numpy.kron was called")

    monkeypatch.setattr(np, "kron", fail)
    result = _term_as_dense(term, block, dims)
    monkeypatch.undo()
    assert result.dtype == complex
    assert np.abs(result - expected).max() < 1e-14
