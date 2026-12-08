"""Utility functions for qalma.operators.states."""

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union, cast

import numpy as np
from qutip import Qobj as _Qobj, tensor as _qutip_tensor

from qalma.operators.arithmetic import SumOperator
from qalma.operators.basic import (
    LocalOperator,
    Operator,
)
from qalma.operators.block import BlockOperator
from qalma.operators.product import (
    ProductOperator,
    ScalarOperator,
)
from qalma.operators.quadratic import QuadraticFormOperator
from qalma.operators.states.basic import (
    DensityOperatorProtocol,
)
from qalma.operators.states.block import BlockDensityOperator
from qalma.operators.states.product import (
    ProductDensityOperator,
)
from qalma.qutip_tools.tools import (
    safe_exp_and_normalize as safe_exp_and_normalize_qobj,
)

__all__ = ["compute_expectation_values"]


def _trivial_compute_epectation_values_product_op(obs):
    result = obs.prefactor
    for l_op in obs.site_factors.values():
        result *= l_op.trace() / l_op.shape[0]
    return result


COMPUTE_EXPECTATION_VALUES_CALLBACKS = {
    dict: lambda arg: {
        key: compute_expectation_values(val) for key, val in arg.items()
    },
    list: lambda arg: [compute_expectation_values(val) for val in arg],
    tuple: lambda arg: tuple(compute_expectation_values(val) for val in arg),
    QuadraticFormOperator: lambda arg: compute_expectation_values(
        arg.as_sum_of_products()
    ),
    ScalarOperator: lambda arg: arg.prefactor,
    LocalOperator: lambda arg: arg.operator.trace() / arg.operator.shape[0],
    ProductOperator: _trivial_compute_epectation_values_product_op,
    SumOperator: lambda arg: sum(compute_expectation_values(op) for op in arg.terms),
    _Qobj: lambda arg: arg.data.trace() / arg.data.shape[0],
}


def acts_over_order(elem):
    """Return the number of sites where the operator `elem` acts over."""
    elem_acts_over = elem.acts_over()
    if elem_acts_over is None:
        return 0
    return -len(elem_acts_over)


def compute_expectation_values(
    obs: Operator | Iterable[Operator] | Dict[Any, Operator],
    state: Optional[DensityOperatorProtocol] = None,
) -> Any:
    """Compute expectation values of objects and iterables.

    Compute the expectation value of an operator or operators in an iterable
    object, relative to the state `state`.
    """
    if state is None:
        callback = COMPUTE_EXPECTATION_VALUES_CALLBACKS.get(type(obs), None)
        if callback is not None:
            return callback(obs)
        if isinstance(obs, SumOperator):
            return sum(compute_expectation_values(term) for term in obs.terms)
        elif hasattr(obs, "expect"):
            return 1.0
        elif isinstance(obs, Operator):
            data = obs.to_qutip(tuple()).data
            return data.trace() / data.shape[0]
        elif hasattr(obs, "__getitem__"):
            return [compute_expectation_values(elem) for elem in obs]
        raise TypeError("type(obs) is not a valid type.")
    return state.expect(obs)


compute_operator_expectation_value = compute_expectation_values


def collect_blocks_for_expect(obs_objs: Union[Operator, Iterable]) -> List[frozenset]:
    """Find the subsystems required to compute the expectation values of obs_objs.

    Parameters
    ----------
    obs_objs : Operator or iterable
        An operator or a container of operators.

    Returns
    -------
    list[frozenset]
        A list of ``frozenset`` objects (site sets), sorted from largest to
        smallest.

    """
    if isinstance(obs_objs, dict):
        return collect_blocks_for_expect(tuple(obs_objs.values()))
    if isinstance(obs_objs, QuadraticFormOperator):
        obs_objs = obs_objs.as_sum_of_products()

    if isinstance(obs_objs, Operator):
        obs_obj = obs_objs
        obs_obj = obs_obj.simplify()
        if isinstance(obs_obj, SumOperator):
            return collect_blocks_for_expect(obs_obj.terms)
        return [obs_obj.acts_over()]
    # tuple or list
    block_set: Set[frozenset] = set()
    for elem in obs_objs:
        block_set.update(collect_blocks_for_expect(elem))
    return sorted(block_set, key=lambda x: -len(x))


def collect_local_states(
    obs_objs: Union[Operator, Iterable],
    global_state,
    _local_states: Optional[Dict[frozenset, DensityOperatorProtocol]] = None,
) -> Dict[frozenset, DensityOperatorProtocol]:
    """Collect local states required for evaluating expectation values.

    Build a dict of local states required to compute the expectation values
    of the observable or the observables contained in ``obs_objs``.

    Parameters
    ----------
    obs_objs : Operator or iterable
        An operator or an iterable containing the operators whose expectation
        values are needed.
    global_state : DensityOperatorProtocol
        The full many-body state.
    _local_states : dict, optional
        Cache of already-computed local states; updated in place.

    Returns
    -------
    dict[frozenset, DensityOperatorProtocol]
        A dict of local states associated to the sites in each key.

    """
    assert obs_objs is not None
    if _local_states is None:
        _local_states = {}
    block_objts = collect_blocks_for_expect(obs_objs)
    for obj_block in (frozenset(blk) for blk in block_objts):
        if obj_block in _local_states:
            continue
        parent_state = global_state
        for block, candidate in sorted(
            _local_states.items(),
            key=lambda x: len(x[0]) if x[0] is not None else 0,
        ):
            if block is not None and obj_block.issubset(block):
                parent_state = candidate
                break
        _local_states[obj_block] = parent_state.partial_trace(obj_block)
    return _local_states


def k_by_site_from_operator(k: Operator) -> Dict[str, Operator]:
    """
    Classify terms of an operator which acts on different sites.

    Maps an operator `k` to a dictionary where keys are site identifiers and
    values are corresponding operators.

    Parameters
    ----------
        k: Operator
            The operator to map.

    Result
    ------
        Dict[str, Operator]
            A dictionary mapping site identifiers to operators.

    Raises
    ------
        TypeError: If the operator type is not supported.
        ValueError: If `BlockOperator` acts on multiple sites.

    """
    offset: float | complex
    if isinstance(k, ScalarOperator):
        system = k.system
        site = next(iter(system.dimensions))
        return {site: k.prefactor * system.site_identity(site)}
    if isinstance(k, LocalOperator):
        return {k.site: k.operator_qutip}
    if isinstance(k, ProductOperator):
        prefactor = getattr(k, "prefactor")
        if prefactor == 0:
            return {}
        sites_op = k.site_factors_qutip
        if len(sites_op) > 1:
            raise ValueError(
                "k must be a sum of one-body operators, but has a term acting on {k.acts_over()}"
            )
        if len(sites_op) == 0:
            system = k.system
            site = next(iter(system.dimensions))
            return {site: prefactor * system.site_identity(site)}
        if prefactor == 1.0:
            return dict(sites_op.items())
        return {site: op * prefactor for site, op in sites_op.items()}
    if isinstance(k, SumOperator):
        result: Dict[str, _Qobj] = {}
        offset = 0
        for term in getattr(k, "terms"):
            if isinstance(term, ScalarOperator):
                offset += term.prefactor
                continue
            if isinstance(term, LocalOperator):
                sub_terms = {term.site: term.operator_qutip}
            elif isinstance(term, (SumOperator, ProductOperator, BlockOperator)):
                # Includes single-site Pauli strings and dense blocks.
                sub_terms = k_by_site_from_operator(term)
            else:
                raise TypeError(f"term of {type(term)} not allowed.")
            for sub_site, sub_term in sub_terms.items():
                if sub_site in result:
                    result[sub_site] = result[sub_site] + sub_term
                else:
                    result[sub_site] = sub_term

        if offset:
            if result:
                offset = offset / len(result)
                result = {site: op - offset for site, op in result.items()}
            else:
                return k_by_site_from_operator(ScalarOperator(offset, k.system))
        return result
    if isinstance(k, BlockOperator):
        acts_over = k.acts_over()
        if acts_over is not None:
            if len(acts_over) == 0:
                return {}
            if len(acts_over) == 1:
                (site,) = acts_over
                return {site: k.to_qutip(tuple())}
        raise ValueError(
            f"Invalid BlockOperator: acts_over={acts_over}. Expected a single act-over site."
        )
    raise TypeError(f"Unsupported operator type: {type(k)}.")


def reduced_state_by_block(
    term: Operator,
    reduced_states_cache: Dict[frozenset, DensityOperatorProtocol],
) -> Optional[DensityOperatorProtocol]:
    """
    Compute reduced states required to evaluate the expectation value of term.

    Compute the reduced DensityOperator for the block where
    `term` acts over, and store it in a cache
    `reduced_states_cache`.
    """
    acts_over = term.acts_over()
    result = reduced_states_cache.get(acts_over, None)
    if result is not None:
        return result

    size = len(acts_over)
    for block in sorted(
        [block for block in reduced_states_cache if block and len(block) > size],
        key=len,
    ):
        if acts_over.issubset(block):
            result = reduced_states_cache[block]
            if result is not None:
                result = result.partial_trace(acts_over)
            reduced_states_cache[acts_over] = result
            return result
    # result = reduced_states_cache.get(None, None)
    # if result is not None:
    #    result = result.partial_trace(acts_over)
    # reduced_states_cache[acts_over] = result
    # return result
    return None


def safe_exp_and_normalize_localop(operator: LocalOperator):
    """Exponentiate a local operator avoiding overflows."""
    system = operator.system
    site = operator.site
    loc_rho, log_z = safe_exp_and_normalize_qobj(operator.operator_qutip)
    logz = sum(
        (
            np.log(dim)
            for site_factor, dim in system.dimensions.items()
            if site != site_factor
        ),
        log_z,
    )
    local_states = {
        site_factor: (
            loc_rho
            if site == site_factor
            else system.site_identity(site_factor) / system.dimensions[site_factor]
        )
        for site_factor in system.sites
    }
    return (
        ProductDensityOperator(
            local_states=local_states,
            system=system,
            normalized=True,
        ),
        logz,
    )


def safe_exp_and_normalize_sumop(
    operator: SumOperator,
) -> Tuple[DensityOperatorProtocol, float]:
    """Exponentiate a sum operator avoiding overflows."""
    logz: float
    operator = operator.simplify()
    if not isinstance(operator, SumOperator):
        return safe_exp_and_normalize(operator)
    terms = operator.terms
    acts_over_terms_or_none = [term.acts_over() for term in terms]
    if any(
        acts_over is None or len(acts_over) > 1 for acts_over in acts_over_terms_or_none
    ):
        return safe_exp_and_normalize_qutip_operator(operator.to_qutip_operator())

    acts_over_terms: List[frozenset] = cast(List[frozenset], acts_over_terms_or_none)

    system = operator.system
    local_generators: Dict[str, _Qobj] = {}
    logz = 0
    for acts_over, term in zip(acts_over_terms, terms):
        if len(acts_over) == 0:
            logz += np.real(term.prefactor)
            continue
        site = next(iter(acts_over))
        op_qutip = term.to_qutip((site,))
        if site in local_generators:
            local_generators[site] = local_generators[site] + op_qutip
        else:
            local_generators[site] = op_qutip

    local_states = {}
    for site, factor_qutip in local_generators.items():
        local_rho, local_f = safe_exp_and_normalize_qobj(factor_qutip)
        local_states[site] = local_rho
        logz += local_f
    for site in system.sites:
        if site not in local_states:
            dim = system.dimensions[site]
            logz += np.log(dim)
            local_states[site] = system.site_identity(site) / dim

    return (
        ProductDensityOperator(
            local_states=local_states,
            system=system,
            normalized=True,
        ),
        logz,
    )


def safe_exp_and_normalize_qutip_operator(
    operator,
) -> Tuple[DensityOperatorProtocol, float]:
    """Exponentiate a qutip operator avoiding overflows."""
    ln_z: float
    system = operator.system
    if isinstance(operator, ScalarOperator):
        ln_z = sum((np.log(dim) for dim in system.dimensions.values()))
        return (
            ProductDensityOperator({}, system=system),
            cast(float, ln_z + operator.prefactor),
        )

    site_names = operator.site_names
    block = tuple(sorted(site_names, key=lambda x: site_names[x]))
    rho_qutip, logz = safe_exp_and_normalize_qobj(
        operator.operator * operator.prefactor
    )
    rest = tuple(sorted(site for site in system.sites if site not in block))
    operator = _qutip_tensor(
        rho_qutip,
        *(system.site_identity(site) / system.dimensions[site] for site in rest),
    )
    logz = logz + sum(np.log(system.dimensions[site]) for site in rest)
    return (
        BlockDensityOperator(
            operator,
            names={site: pos for pos, site in enumerate(block + rest)},
            system=system,
        ),
        logz,
    )


def safe_exp_and_normalize(operator):
    """Exponenciate an operator avoiding overflows.

    Compute the decomposition ``exp(operator) = rho * exp(f)`` where
    ``f = log Tr[exp(operator)]``, avoiding numerical overflow.

    Parameters
    ----------
    operator : Operator
        The operator to exponentiate.

    Returns
    -------
    tuple
        A pair ``(rho, f)`` where ``rho = exp(operator) / Tr[exp(operator)]``
        is the normalised exponential and ``f`` is the log of the
        normalisation constant.

    """
    if isinstance(operator, ScalarOperator):
        system = operator.system
        ln_z = sum((np.log(dim) for dim in system.dimensions.values()))
        return (ScalarOperator(np.exp(-ln_z), system), ln_z + operator.prefactor)
    if isinstance(operator, LocalOperator):
        return safe_exp_and_normalize_localop(operator)
    if isinstance(operator, SumOperator):
        return safe_exp_and_normalize_sumop(operator)
    if isinstance(operator, Operator):
        operator = operator.to_qutip_operator()
    if isinstance(operator, BlockOperator):
        return safe_exp_and_normalize_qutip_operator(operator)
    if isinstance(operator, ScalarOperator):
        system = operator.system
        ln_z = sum((np.log(dim) for dim in system.dimensions.values()))
        return (ScalarOperator(np.exp(-ln_z), system), ln_z + operator.prefactor)

    assert isinstance(operator, _Qobj), f"type={type(operator)} should not be here."

    # assume Qobj or any other class with a compatible interface.
    return safe_exp_and_normalize_qobj(operator)
