"""Basic unit test."""

from test.helper import (
    OPERATOR_TYPE_CASES,
    SUBSYSTEMS,
    TEST_CASES_STATES,
    check_equality,
    check_operator_equality,
)

import numpy as np
import pytest

from qalma.operators.states import ProductDensityOperator

np.set_printoptions(
    edgeitems=30, linewidth=100000, formatter={"float": lambda x: "%.3g" % x}
)


def brute_force_reduce(operator, sites, state):
    """Compute the reduced operator by brute force."""
    print("  ", 50 * "-")
    print("    brute force   ")
    print("sites:", sites)
    operator = operator.to_qutip_operator()

    environment = frozenset(operator.system) - sites
    if not environment:
        return operator
    if state is None:
        state = ProductDensityOperator({}, system=operator.system)
    isproduct = isinstance(state, ProductDensityOperator)
    state = state.to_qutip_operator()
    state_env = state.to_qutip_operator().partial_trace(environment)
    assert abs(state_env.to_qutip().tr() - 1.0) < 1e-9

    print("operator acts over:", operator.acts_over())
    print("sites:", sites)
    print("environment:", environment)
    print("operator", type(operator))
    print("state_env", type(state_env), state_env.tr())
    sigma_op = operator * state_env
    print("operator:\n", operator)
    print("state_env:\n", state_env)
    print("sigma_op:\n", type(sigma_op), sigma_op)
    operator_red = (sigma_op).partial_trace(sites)

    print("reduced:\n", operator_red)
    print("local state:\n", state.partial_trace(frozenset(["1[0]"])))

    if isproduct:
        assert check_equality(state.expect(operator), state.expect(operator_red))
    return operator_red


@pytest.mark.parametrize(
    ["operator_name", "state_name", "sites"],
    [
        (op_name, state_name, sites)
        for op_name in OPERATOR_TYPE_CASES
        for state_name in TEST_CASES_STATES
        for sites in SUBSYSTEMS
    ]
    + [(op_name, "", sites) for op_name in OPERATOR_TYPE_CASES for sites in SUBSYSTEMS],
)
def test_reduce_ops(operator_name, state_name, sites):
    """Test reduce operator function."""
    operator = OPERATOR_TYPE_CASES[operator_name]
    state = TEST_CASES_STATES.get(state_name, None)
    # if not isinstance(operator, ProductOperator):
    #    return

    sites = frozenset(sites)
    red_op = operator.reduce(sites, state).simplify()
    bf_op = brute_force_reduce(operator, sites, state)
    print("\nbrute force\n", 20 * "*", "\n", bf_op)
    print("\nbrute force\n", 20 * "*", "\n", bf_op.to_qutip(tuple(red_op.acts_over())))
    print("\ncomputed\n", 20 * "*", "\n", red_op)
    print("\ncomputed\n", 20 * "*", "\n", type(red_op), red_op.to_qutip())
    assert check_operator_equality(red_op, bf_op, tolerance=2e-7)
