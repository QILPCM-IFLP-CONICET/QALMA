"""Test functions that implement n-body projections."""

import os
from itertools import combinations
from test.helper import (
    CHAIN_SIZE,
    HAMILTONIAN,
    OPERATOR_TYPE_CASES,
    PRODUCT_GIBBS_GENERATOR_TESTS,
    SITES,
    SX_A,
    SX_B,
    SX_TOTAL,
    SYSTEM,
    TEST_CASES_STATES,
    check_operator_equality,
)

import numpy as np
import pytest
import qutip

from qalma.meanfield import project_meanfield
from qalma.operators import (
    BlockOperator,
    LocalOperator,
    OneBodyOperator,
    ProductOperator,
    ScalarOperator,
    SumOperator,
)
from qalma.operators.states import (
    GibbsProductDensityOperator,
    ProductDensityOperator,
)
from qalma.projections import one_body_from_qutip_operator
from qalma.projections.nbody import (
    _project_block_operator,
    _project_product_operator,
    project_to_n_body_operator,
)
from qalma.settings import QALMA_TOLERANCE

TEST_STATES = {"None": None}
TEST_STATES.update(
    {
        name: TEST_CASES_STATES[name]
        for name in (
            "fully mixed",
            "z semipolarized",
            "x semipolarized",
            "first full polarized",
            "gibbs_sz",
            "gibbs_sz_as_product",
            "gibbs_sz_bar",
        )
    }
)

TEST_OPERATORS = {
    "sx_total": SX_TOTAL,
    "-sx_total - sx_total^2/(N-1)": (
        -SX_TOTAL - SX_TOTAL * SX_TOTAL / (CHAIN_SIZE - 1)
    ),
    "sx_A*sx_B": SX_A * SX_B,
}
EXPECTED_PROJECTIONS = {}


# sx_total is not modified
EXPECTED_PROJECTIONS["sx_total"] = {name: SX_TOTAL for name in TEST_STATES}


# TODO: build this analytically
EXPECTED_PROJECTIONS["-sx_total - sx_total^2/(N-1)"] = {
    name: (
        SX_TOTAL * (-1 - 2 * 0.343947)
        + CHAIN_SIZE * (0.25 / (CHAIN_SIZE - 1) - 0.0483673)
    )
    for name in TEST_STATES
}
EXPECTED_PROJECTIONS["-sx_total - sx_total^2/(N-1)"]["x semipolarized"] = (
    -1 - 2 * 0.343947
) * SX_TOTAL + 0.1399

EXPECTED_PROJECTIONS["sx_A*sx_B"] = {
    name: ScalarOperator(0, SYSTEM) for name in TEST_STATES
}
EXPECTED_PROJECTIONS["sx_A*sx_B"]["x semipolarized"] = -0.00386592 + -0.0621765 * (
    SX_A + SX_B
)  # aqui


##################################### Heavier tests #####################################################


if str(os.environ.get("QALMA_ALLTESTS", "0")) not in ("0", "False"):
    ## Full Identity:
    TEST_OPERATORS["2^CHAIN_SIZE*Identity"] = ProductOperator(
        {name: 2 * site_descr["identity"] for name, site_descr in SYSTEM.sites.items()},
        1,
        SYSTEM,
    )
    EXPECTED_PROJECTIONS["2^CHAIN_SIZE*Identity"] = {
        name: TEST_OPERATORS["2^CHAIN_SIZE*Identity"] for name in TEST_STATES
    }

    # Square of the Hamiltonian (many 4-body operators)
    TEST_OPERATORS["Hamiltonian^2"] = HAMILTONIAN * HAMILTONIAN

    # Hard to converge: frustrated Hamiltonian
    TEST_OPERATORS["sx_total + sx_total^2/(N-1)"] = SX_TOTAL + SX_TOTAL * SX_TOTAL / (
        CHAIN_SIZE - 1
    )
    # TODO: build this analytically
    EXPECTED_PROJECTIONS["sx_total + sx_total^2/(N-1)"] = {
        name: (
            SX_TOTAL * (1 - 2 * 0.23105)
            + CHAIN_SIZE * (0.25 / (CHAIN_SIZE - 1) - 0.23105**2)
        )
        for name in TEST_STATES
    }
    EXPECTED_PROJECTIONS["sx_total + sx_total^2/(N-1)"]["x semipolarized"] = (
        1 - 2 * 0.3175
    ) * SX_TOTAL - 0.0700809


######################################################


def reference_projection(operator, n_max, sigma):
    r"""Reference n-body projection, independent of the library routines.

    Applies :math:`\sum_{|T|\le n}Q_T\otimes P_{S\setminus T}` to the dense
    matrix of ``operator`` over all the sites, with
    :math:`P_i(X)=\mathrm{Tr}_i(\sigma_i X)\otimes 1_i`, :math:`Q_i=1-P_i`, and
    :math:`\sigma_i` the single-site marginals of ``sigma``.
    """
    sites = SITES
    k = len(sites)
    dims = [SYSTEM.dimensions[site] for site in sites]
    tensor = operator.to_qutip(sites).full().reshape(dims + dims)
    rhos = [
        (
            np.eye(dim) / dim
            if sigma is None
            else sigma.partial_trace(frozenset({site})).to_qutip().full()
        )
        for site, dim in zip(sites, dims)
    ]

    def apply_p(x, i):
        moved = np.moveaxis(x, (i, k + i), (0, 1))
        reduced = np.tensordot(rhos[i].T, moved, axes=([0, 1], [0, 1]))
        restored = np.multiply.outer(np.eye(dims[i]), reduced)
        return np.moveaxis(restored, (0, 1), (i, k + i))

    result = np.zeros_like(tensor)
    for n_t in range(n_max + 1):
        for subset in combinations(range(k), n_t):
            term = tensor
            for i in range(k):
                p_term = apply_p(term, i)
                term = term - p_term if i in subset else p_term
            result = result + term
    dim = int(np.prod(dims))
    return result.reshape(dim, dim)


def check_against_reference(result, operator, n_max, sigma, tolerance):
    """True if ``result`` is the reference projection of ``operator``."""
    expected = reference_projection(operator, n_max, sigma)
    distance = np.linalg.norm(result.to_qutip(SITES).full() - expected)
    if distance > tolerance:
        print(f"distance to the reference projection: {distance}")
    return distance < tolerance


@pytest.mark.parametrize(["op_name", "op_test"], list(TEST_OPERATORS.items()))
def test_n_body_projection_matches_reference(op_name, op_test):
    """The projection of the operators matches the reference projection, and
    preserves the hermiticity.
    """
    failed = []
    isherm = op_test.isherm
    for state_name, sigma0 in TEST_STATES.items():
        for n_body in range(1, 4):
            result = project_to_n_body_operator(op_test, n_body, sigma0)
            if isherm:
                assert (
                    result.isherm
                ), "project_to_n_body_operator should preserve hermiticity"
            if not check_against_reference(result, op_test, n_body, sigma0, 1e-8):
                failed.append((state_name, n_body))
    assert not failed, f"Projections do not match the reference for {failed}."


@pytest.mark.parametrize("n_body", [1, 2])
def test_sum_of_blocks_matches_reference(n_body):
    """A sum of dense blocks, given with their supports out of order, matches
    the reference projection.

    The supports of the reductions of a batch of blocks must be matched with
    their matrices in the order of the batch (a sorted list of supports was
    matched before with the matrices in the original order).
    """
    rng = np.random.default_rng(7)
    supports = [(2, 3), (0, 1, 2), (1, 3), (0, 2, 3), (1, 2, 3), (0, 1)]
    blocks = []
    for support in supports:
        names = [SITES[pos] for pos in support if pos < len(SITES)]
        dims = [SYSTEM.dimensions[name] for name in names]
        dim = int(np.prod(dims))
        matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        blocks.append(
            BlockOperator(
                qutip.Qobj(matrix + matrix.conj().T, dims=[dims, dims]),
                SYSTEM,
                names={name: i for i, name in enumerate(names)},
            )
        )
    operator = SumOperator(tuple(blocks), SYSTEM)
    failed = []
    for state_name, sigma0 in TEST_STATES.items():
        result = project_to_n_body_operator(operator, n_body, sigma0)
        if not check_against_reference(result, operator, n_body, sigma0, 1e-8):
            failed.append(state_name)
    assert not failed, f"Projections do not match the reference for {failed}."


@pytest.mark.parametrize(["op_name", "op_test"], list(TEST_OPERATORS.items()))
def test_block_projection_matches_reference(op_name, op_test):
    """The projection of dense blocks matches the reference projection."""
    op_test = op_test.to_qutip_operator()
    assert isinstance(op_test, BlockOperator)
    failed = []
    for state_name, sigma0 in TEST_STATES.items():
        if not isinstance(sigma0, ProductDensityOperator):
            continue
        for n_body in range(0, 4):
            result = _project_block_operator(op_test, n_body, sigma0)
            if not check_against_reference(result, op_test, n_body, sigma0, 1e-8):
                failed.append((state_name, n_body))
    assert not failed, f"Projections do not match the reference for {failed}."


@pytest.mark.parametrize(["op_name", "op_test"], list(TEST_OPERATORS.items()))
def test_product_projection_matches_reference(op_name, op_test):
    """The projection of product operators matches the reference projection."""
    if not isinstance(op_test, ProductOperator):
        op_test = op_test.to_qutip_operator().as_sum_of_products()
    if not isinstance(op_test, ProductOperator):
        if isinstance(op_test, SumOperator):
            op_test = sorted(op_test.terms, key=lambda x: len(x.acts_over()))[-1]
        else:
            return
    failed = []
    for state_name, sigma0 in TEST_STATES.items():
        if not isinstance(sigma0, ProductDensityOperator):
            continue
        for n_body in range(0, 4):
            result = _project_product_operator(op_test, n_body, sigma0)
            if not check_against_reference(result, op_test, n_body, sigma0, 1e-8):
                failed.append((state_name, n_body))
    assert not failed, f"Projections do not match the reference for {failed}."


@pytest.mark.parametrize("op_name", list(TEST_OPERATORS))
def test_idempotency_nbody_projection(op_name):
    """Projecting onto three-body operators and then onto two-body operators is
    the same as projecting onto two-body operators.

    Also check if hermiticity is preserved.
    """
    projection_name = "project_to_n_body_operator"
    projection_function = project_to_n_body_operator
    op_test = TEST_OPERATORS[op_name]
    print("testing the consistency of projection in", op_name)
    isherm = op_test.isherm
    op_sq = op_test * op_test
    if isherm:
        assert op_sq.isherm

    proj_sq_3 = projection_function(op_sq, 3)
    if isherm:
        assert op_sq.isherm
    proj_sq_2 = projection_function(op_sq, 2)
    if isherm:
        assert op_sq.isherm
    proj_sq_3_2 = projection_function(proj_sq_3, 2)
    if isherm:
        assert op_sq.isherm

    assert check_operator_equality(proj_sq_2, proj_sq_3_2, 5e-7), (
        f"Projections on two-body manifold using {projection_name} does not match for "
        f"{op_name} and {op_name} projected on the three body manyfold"
    )


@pytest.mark.parametrize(
    ["state_name", "state"],
    [
        (state_name, state)
        for state_name, state in TEST_CASES_STATES.items()
        if isinstance(state, (GibbsProductDensityOperator, ProductDensityOperator))
    ],
)
def test_2body_to_1body_product_projection(state_name, state):
    projection_function = project_to_n_body_operator
    print(
        "Check that two-body operators project correctly to one body operators for the state",
        state_name,
    )
    for op_name, op_prod in TEST_OPERATORS.items():
        if not isinstance(op_prod, ProductOperator):
            continue
        if len(op_prod.acts_over()) != 2:
            continue
        print("* testing against", op_name)
        site1, site2 = op_prod.site_factors
        op1, op2 = op_prod.site_factors_qutip[site1], op_prod.site_factors_qutip[site2]
        rho_1 = state.partial_trace(frozenset([site1]))
        rho_2 = state.partial_trace(frozenset([site2]))
        op1_expect = (rho_1.to_qutip() * op1).tr()
        op2_expect = (rho_2.to_qutip() * op2).tr()
        projected_operator_analytical = (
            ScalarOperator(op1_expect * op2_expect, SYSTEM)
            + LocalOperator(site1, (op1 - op1_expect) * op2_expect, SYSTEM)
            + LocalOperator(site2, (op2 - op2_expect) * op1_expect, SYSTEM)
        )
        projected_operator = projection_function(op_prod, 1, state)
        if not check_operator_equality(
            projected_operator, projected_operator_analytical, tolerance=2e-8
        ):
            print("projections are different:\n")
            print("function:\n", projected_operator)
            print("analytical:\n", projected_operator_analytical)
            print(
                "difference:\n",
                (projected_operator - projected_operator_analytical).to_qutip(
                    tuple([site1, site2])
                ),
            )
            assert False, "Projection mismatches"


@pytest.mark.parametrize(["op_name", "op_test"], list(TEST_OPERATORS.items()))
def test_self_consistent_meanfield_projection(op_name, op_test):
    """Test the mean field projection over different states."""
    if op_name not in EXPECTED_PROJECTIONS:
        return
    expected = EXPECTED_PROJECTIONS[op_name]
    failed = {}
    print(f"projecting <<{op_name}>> in mean field")

    for state_name, sigma0 in TEST_STATES.items():
        print("sigma state:", state_name)
        result = project_meanfield(op_test, sigma0, max_it=30)
        sigma_MF = GibbsProductDensityOperator(result)
        print("  <sx>_MF=", sigma_MF.expect(SX_TOTAL) / CHAIN_SIZE)
        sigma_MF_expected = GibbsProductDensityOperator(expected[state_name])
        print("  <sx>_MF_expected=", sigma_MF_expected.expect(SX_TOTAL) / CHAIN_SIZE)

        if not check_operator_equality(
            expected[state_name].to_qutip(), result.to_qutip(), 1e-3
        ):
            print("   ->failed")
            failed[state_name] = (
                f"\n\n result:\n{result}\n\n expected:\n{expected[state_name]}\n\nDelta:{result.to_qutip()-expected[state_name].to_qutip()}"
            )
    if failed:
        for fail in failed:
            print(f" failed with <<{fail}>> as state seed. ")
            print(failed[fail])
        fail_msg = (
            "Self-consistency failed for some seeds:"
            + "".join(key for key in failed)
            + "."
        )
        assert False, fail_msg


@pytest.mark.parametrize(["op_name", "op_test"], list(TEST_OPERATORS.items()))
def test_meanfield_projection_with_dense_block_projections(op_name, op_test):
    """The self-consistent mean field projection uses ``proj_func``, and gives
    the same result if the operator is projected through its dense block.
    """
    calls = []

    def dense_projection(operator, n_max, sigma):
        calls.append(n_max)
        return project_to_n_body_operator(operator.to_qutip_operator(), n_max, sigma)

    failed = []
    for state_name, sigma0 in TEST_STATES.items():
        calls.clear()
        result_m = project_meanfield(op_test, sigma0, proj_func=dense_projection)
        assert calls, "project_meanfield did not use proj_func"
        result_n = project_meanfield(op_test, sigma0)
        if not check_operator_equality(result_m.to_qutip(), result_n.to_qutip()):
            failed.append(state_name)
    assert not failed, f"Mean field projections differ for the seeds {failed}."


@pytest.mark.parametrize(
    ["operator_case", "operator"], list(OPERATOR_TYPE_CASES.items())
)
def test_one_body_from_qutip_operator_1(operator_case, operator):
    """Test if the `one_body_from_qutip_operator` function returns the right
    type of operator.
    """
    print(operator_case, "as scalar + one body + rest")
    result = one_body_from_qutip_operator(operator.to_qutip_operator())

    assert check_operator_equality(
        result.to_qutip(), operator.to_qutip()
    ), "operators are not equivalent."
    if isinstance(result, (ScalarOperator, OneBodyOperator, LocalOperator)):
        return
    assert isinstance(
        result, SumOperator
    ), "the result must be a one-body operator or a sum"
    terms = result.terms
    assert len(terms) <= 3, "the result should have at most three terms."
    if not isinstance(terms[-1], (ScalarOperator, OneBodyOperator, LocalOperator)):
        last = terms[-1]
        terms = terms[:-1]
        assert abs(last.tr()) < QALMA_TOLERANCE, "Reminder term should have zero trace."
        assert (
            abs(terms[-1].tr()) < QALMA_TOLERANCE
        ), "One-body term should have zero trace."

    assert (
        isinstance(result, (ScalarOperator, OneBodyOperator, LocalOperator))
        for term in terms
    ), "first two terms should be one-body operators"


def test_one_body_from_qutip_operator_2():
    """one_body_from_qutip_operator tries to decompose
    an operator K in the sparse Qutip form into
    a sum of two operators
    K = K_0 + Delta K
    with K_0 a OneBodyOperator and
    DeltaK s.t.
    Tr[DeltaK sigma]=0.
    """
    failed = {}

    def check_result(qutip_op, result):
        # Check the structure of the result:
        average, one_body, remainder = result.terms
        assert isinstance(
            average,
            (
                float,
                complex,
                ScalarOperator,
            ),
        )
        assert isinstance(
            one_body,
            (
                LocalOperator,
                ScalarOperator,
                ProductOperator,
                OneBodyOperator,
            ),
        ), f"Type of the One-body term {type(one_body)} was not the expected.\n{one_body}"
        assert isinstance(remainder, BlockOperator)
        # Check that the remainder and the one body terms have
        # zero mean:
        if state is None:
            assert abs(one_body.to_qutip().tr()) < QALMA_TOLERANCE
            assert abs((remainder.to_qutip()).tr()) < QALMA_TOLERANCE
        else:
            error_one_body_tr = abs((one_body.to_qutip() * state.to_qutip()).tr())
            if error_one_body_tr > QALMA_TOLERANCE:
                failed.setdefault((operator_name, state_name), {})[
                    "one body tr"
                ] = error_one_body_tr
            remainder_tr = abs((remainder.to_qutip() * state.to_qutip()).tr())
            if remainder_tr > QALMA_TOLERANCE:
                failed.setdefault((operator_name, state_name), {})[
                    "remainder tr"
                ] = remainder_tr
        # Check the consistency
        if not check_operator_equality(qutip_op.to_qutip(), result.to_qutip()):
            print(f"decomposition failed {state_name} for {operator_name}")
            failed.setdefault((state_name, operator_name), {})[
                "operator equality"
            ] = False

    for operator_name, test_operator in TEST_OPERATORS.items():
        full_sites = tuple(test_operator.system.sites)
        print(
            "\n",
            60 * "-",
            "\n# operator name",
            operator_name,
            "of type",
            type(test_operator),
        )
        qutip_op = test_operator.to_qutip_operator()
        print("      ->qutip_op", type(qutip_op), qutip_op.acts_over())
        for state_name, state in TEST_STATES.items():
            print(f"  - on state {state_name}")
            print("      * as BlockOperator")
            result = one_body_from_qutip_operator(qutip_op, state)
            check_result(qutip_op, result)
            print("      * as Qobj")
            result = one_body_from_qutip_operator(qutip_op.to_qutip(full_sites), state)
            check_result(qutip_op, result)

    if failed:
        print("Discrepances:")
        print("~~~~~~~~~~~~~")
        for key, errors in failed.items():
            print("   in ", key)
            for err_key, error in errors.items():
                print("    ", err_key, error)

        assert False, "discrepances"


@pytest.mark.parametrize(
    ["operator_case", "operator", "name_ref", "gen"],
    [
        (
            operator_case,
            operator,
            name_ref,
            gen,
        )
        for operator_case, operator in OPERATOR_TYPE_CASES.items()
        for name_ref, gen in PRODUCT_GIBBS_GENERATOR_TESTS.items()
    ],
)
def test_one_body_from_qutip_operator_with_reference_state(
    operator_case, operator, name_ref, gen
):
    sigma = GibbsProductDensityOperator(gen)

    print(operator_case, "as (scalar + one body + rest) w.r.t. " + name_ref)
    result = one_body_from_qutip_operator(operator.to_qutip_operator(), sigma)

    print("operator\n", operator)
    print("operator ->qutip operator\n", operator.to_qutip())
    print("result:\n", result)
    if isinstance(result, SumOperator):
        print("result:\n", result.terms)

    assert check_operator_equality(
        result, operator, 1e-6
    ), "operators are not equivalent."
    if isinstance(result, (ScalarOperator, OneBodyOperator, LocalOperator)):
        return
    assert isinstance(
        result, SumOperator
    ), "the result must be a one-body operator or a sum"
    terms = result.terms
    assert len(terms) <= 3, "the result should have at most three terms."
    print("    types:", [type(term) for term in terms])
    print("    expectation values:", [sigma.expect(term) for term in terms])
    print(
        "    expectation value:",
        sigma.expect(operator),
        sigma.expect(result),
        sigma.expect(operator.to_qutip_operator()),
    )

    if not isinstance(terms[-1], (ScalarOperator, OneBodyOperator, LocalOperator)):
        last = terms[-1]
        terms = terms[:-1]
        assert (
            abs(sigma.expect(last)) < QALMA_TOLERANCE
        ), "Reminder term should have zero mean."
        assert (
            abs(sigma.expect(terms[-1])) < QALMA_TOLERANCE
        ), "One-body term should have zero mean."
        # TODO: check also the orthogonality between last and one-body terms.

    assert (
        isinstance(result, (ScalarOperator, OneBodyOperator, LocalOperator))
        for term in terms
    ), "first two terms should be one-body operators"
