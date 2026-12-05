"""Contract of the argument ``block`` of ``to_qutip``, for all the classes.

* the sites of ``block`` come first, in the given order, so permuting the block
  permutes the tensor factors;
* a name that is not a site of the system is an error (``KeyError``) in every
  class, instead of being ignored by some and rejected by others.
"""

from test.helper import OPERATOR_TYPE_CASES, SITES, SYSTEM, TEST_CASES_STATES

import numpy as np
import pytest
import qutip

from qalma.operators import PauliSumOperator

UNKNOWN = "no such site"

#: Operators and states of the helper, plus a sum of Pauli strings.
CASES = {
    **{f"operator: {name}": op for name, op in OPERATOR_TYPE_CASES.items()},
    **{f"state: {name}": state for name, state in TEST_CASES_STATES.items()},
    "pauli sum": PauliSumOperator([1, 6, 9], [1.0, 2.0, 3.0], SYSTEM),
}


@pytest.mark.parametrize("name", list(CASES))
def test_unknown_site_is_an_error(name):
    """A block with a name that is not a site raises ``KeyError``."""
    operator = CASES[name]
    acts_over = tuple(sorted(operator.acts_over()))
    for block in (acts_over + (UNKNOWN,), (UNKNOWN,) + acts_over, (UNKNOWN,)):
        with pytest.raises(KeyError, match="not sites of the system"):
            operator.to_qutip(block)


@pytest.mark.parametrize("name", list(CASES))
def test_permuted_block_permutes_the_factors(name):
    """With a block with all the sites, ``to_qutip`` follows its order."""
    operator = CASES[name]
    sites = tuple(sorted(SITES))
    full = operator.to_qutip(sites)
    if not isinstance(full, qutip.Qobj):
        pytest.skip("scalar")
    for shift in (1, 2):
        block = sites[shift:] + sites[:shift]
        expected = full.permute([sites.index(site) for site in block])
        result = operator.to_qutip(block)
        assert result.dims == expected.dims
        assert np.allclose(result.full(), expected.full(), atol=1e-10)
