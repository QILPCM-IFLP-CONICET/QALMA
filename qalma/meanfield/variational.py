"""Variational Mean-field.

Build variational approximations to a Gibbsian state, following the
variational principle of :cite:t:`Bogoliubov1958` and the spectral field
truncation of :cite:t:`Bartolome2026`.
"""

import logging
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, cast

import numpy as np
from numpy.random import random_sample as _random_sample
from qutip import Qobj  # type: ignore[import-untyped]
from scipy.optimize import minimize as _minimize

from qalma.operators import LocalOperator, OneBodyOperator, Operator
from qalma.operators.arithmetic import SumOperator
from qalma.operators.coupling import CouplingOperator, split_coupling
from qalma.model import SystemDescriptor
from qalma.operators.block import as_operator as _as_operator
from qalma.operators.quadratic import (
    QuadraticFormOperator,
    build_quadratic_form_from_operator,
)
from qalma.operators.quadratic.build import DEGENERACY_RTOL
from qalma.operators.states import ProductDensityOperator
from qalma.operators.states.gibbs import GibbsProductDensityOperator
from qalma.operators.states.quadratic_expect import quadratic_form_variance
from qalma.projections import n_body_projection
from qalma.qutip_tools.tools import _to_array, safe_exp_and_normalize
from qalma.settings import DEFAULT_MAX_NUMBER_OF_FIELDS, QALMA_TOLERANCE

from .product_kernel import ProductStateKernel, SearchState, UnsupportedOperatorError

logger = logging.getLogger(__name__)

__all__ = [
    "compute_free_energy",
    "compute_t_score",
    "compute_variance",
    "variational_quadratic_mfa",
    "self_consistent_mf",
]


def compute_t_score(
    sigma: GibbsProductDensityOperator | ProductDensityOperator,
    k: Operator,
    _f_exact: Optional[float] = None,
    reference: Optional[str] = None,
):
    r"""
    Compute the T-score of a variational mean-field state.

    Given a target state :math:`\rho=e^{-k}/Z` and a trial state
    :math:`\sigma`, the operator

    .. math::
       \hat{F} = \ln\sigma + k

    (the log-ratio :math:`\ln\sigma-\ln\rho` up to the constant
    :math:`\ln Z`) fluctuates under :math:`\sigma` unless :math:`\sigma=\rho`.
    The T-score is the thermal analogue of the V-score of Wu et al. and is
    defined as

    .. math::
        T = \frac{N\,\operatorname{Var}_\sigma(\hat{F})}{(F[\sigma]-F_\infty)^2},
        \qquad
        F[\sigma]=\operatorname{Tr}[\sigma(\ln\sigma+k)],

    where :math:`N` is the number of sites over which :math:`k` acts and
    :math:`F_\infty = F[\mathbb{1}/d] = \operatorname{Tr}[k]/d - N\ln q`
    is the variational free energy of the maximally mixed state.
    Since :math:`F[\sigma]-F_\infty` is a difference of free energies, the
    T-score is invariant under shifts of ``k`` by a constant, and **it does not
    need the exact free energy**: it can be computed for systems that are too
    large for exact diagonalisation. In the limit :math:`\beta\to\infty` it
    reduces to the V-score :math:`N\,\operatorname{Var}(H)/(E-E_\infty)^2`,
    with :math:`E_\infty=\operatorname{Tr}[H]/d`.

    The T-score is zero for :math:`\sigma=\rho` and infinite if
    :math:`\sigma` is the maximally mixed state (and it fluctuates).
    It has no universal threshold: it depends on the size of
    :math:`|F[\sigma]-F_\infty|/N`, so it is used to rank approximations of
    the same model. The same Var and :math:`F` give an estimate of the
    relative error of the free energy: with :math:`x=\operatorname{Var}/
    (2|F-F_\infty|)`, the fraction of the gap :math:`F_\infty-F_{\rm exact}`
    that is missed is about :math:`x/(1+x)`.

    Parameters
    ----------
    sigma : GibbsProductDensityOperator or ProductDensityOperator
        The trial (approximate) state.
    k : Operator
        The target generator: the exact state is :math:`\rho = e^{-k}/Z`.
    _f_exact : Optional[float]
        The exact free energy :math:`-\ln{\rm Tr}[e^{-k}]`. If it is given,
        the older definition :math:`N\operatorname{Var}_\sigma(\hat F)/
        (F[\sigma]-F_{\rm exact})^2` is used (the denominator is the true
        error of the free energy). Requires exact diagonalisation.
    reference : {"mixed", "exact"}, optional
        Reference free energy in the denominator: ``"mixed"``
        (:math:`F_\infty`, the default) or ``"exact"``. The default is
        ``"exact"`` if ``_f_exact`` is given, and ``"mixed"`` otherwise. With
        ``reference="exact"`` and no ``_f_exact``, the exact free energy is
        computed by dense diagonalisation.

    Returns
    -------
    tscore : float
        The T-score. Always :math:`\ge 0`; ``inf`` if the denominator
        vanishes and the variance does not.
    f_mf : float
        The variational free energy :math:`F[\sigma]={\rm Tr}[\sigma(k+\ln\sigma)]`.
    var_f : float
        :math:`\operatorname{Var}_\sigma(\hat{F})`, the numerator of the
        T-score.

    See Also
    --------
    compute_free_energy : Computes :math:`F[\sigma] = \mathrm{Tr}[\sigma(k + \log\sigma)]`.
    variational_mfa : Main variational solver.

    Examples
    --------
    >>> from qalma import build_system
    >>> from qalma.operators.states import GibbsProductDensityOperator
    >>> system = build_system("chain lattice", "spin", L=6)
    >>> ham = system.global_operator("Hamiltonian")
    >>> sz_total = system.global_operator("Sz")
    >>> sigma = GibbsProductDensityOperator(sz_total)
    >>> tscore, mean_F, var_F = compute_t_score(sigma, sz_total)
    >>> tscore
    0.0

    For a Hamiltonian with interactions the product states are only an
    approximation, and the T-score is positive:

    >>> from qalma.meanfield import variational_quadratic_mfa
    >>> sigma_var = variational_quadratic_mfa(2.0 * ham)
    >>> tscore, mean_F, var_F = compute_t_score(sigma_var, 2.0 * ham)
    >>> bool(tscore > 0)
    True
    """
    if reference is None:
        reference = "mixed" if _f_exact is None else "exact"
    if reference not in ("mixed", "exact"):
        raise ValueError(f"reference must be 'mixed' or 'exact', not {reference!r}")

    f_hat, mean_f, var_f = _log_ratio_moments(sigma, k)
    size = len(f_hat.acts_over())
    f_mf = float(np.real(mean_f))

    if reference == "mixed":
        # F_inf = F[1/d]: needs only the trace of k, no diagonalisation.
        f_ref = compute_free_energy(None, k)
    else:
        if _f_exact is None:
            # -log Z_k = -log Tr[e^{-k}], by dense diagonalisation
            _, log_z = safe_exp_and_normalize(-k.to_qutip(tuple()))
            k_acts_over = k.acts_over()
            log_z += sum(
                np.log(dim)
                for site, dim in k.system.dimensions.items()
                if site not in k_acts_over
            )
            f_ref = -log_z
        else:
            f_ref = _f_exact
        # ``f_mf`` is a free energy, ``-log Z`` is its lower bound
        assert f_mf - f_ref > -1e-9 * max(1.0, abs(f_ref)), (
            f"T-score: F_mf={f_mf:.6g} < F_exact={f_ref:.6g}; "
            "this should not happen — check units or numerical precision."
        )

    delta = f_mf - f_ref
    scale = max(1.0, abs(f_ref))
    if var_f < 1e-12 * scale**2:
        return 0.0, f_mf, var_f
    if abs(delta) < 1e-12 * scale:
        return float("inf"), f_mf, var_f
    return size * var_f / delta**2, f_mf, var_f


def compute_variance(
    sigma: "GibbsProductDensityOperator | ProductDensityOperator",
    k: "Operator",
) -> float:
    r"""Variance of the log-ratio operator :math:`\hat{F} = k - \kappa` under :math:`\sigma`.

    Computes

    .. math::

        \operatorname{Var}_\sigma(\hat{F})
            = \langle \hat{F}^2 \rangle_\sigma -
              \langle \hat{F}\rangle_\sigma^2

    where :math:`\kappa = -\log\sigma` is the generator of the trial state
    and :math:`k` is the generator of the target Gibbs state
    :math:`\rho = e^{-k}/Z`.

    This is the numerator of the T-score (see :func:`compute_t_score`) and
    is available without knowing the exact partition function :math:`Z`.
    It is an intensive quantity when normalised by the system size :math:`N`
    and serves as a convergence diagnostic for large systems where full
    diagonalisation is not feasible.

    Parameters
    ----------
    sigma : GibbsProductDensityOperator or ProductDensityOperator
        The trial (approximate) product state.  Its generator
        :math:`\kappa = -\log\sigma` is extracted via ``sigma.logm()``.
    k : Operator
        The generator of the target state :math:`\rho = e^{-k}/Z`.
        Should include the inverse temperature, i.e. ``k = beta * H``.

    Returns
    -------
    float
        :math:`\operatorname{Var}_\sigma(\hat{F}) \ge 0`.

    See Also
    --------
    compute_t_score : T-score, which normalises this variance by
        :math:`N\,\langle\hat{F}\rangle_\sigma^2`.
    compute_free_energy : Variational free energy
        :math:`F[\sigma] = \mathrm{Tr}[\sigma(k + \log\sigma)]`.

    Examples
    --------
    >>> from qalma import build_system
    >>> from qalma.operators.states import GibbsProductDensityOperator
    >>> system = build_system("chain lattice", "spin", L=4)
    >>> k = system.global_operator("Sz")
    >>> sigma = GibbsProductDensityOperator(k)
    >>> bool(abs(compute_variance(sigma, k)) < 1e-12)
    True
    """
    return _log_ratio_moments(sigma, k)[2]


def _log_ratio_moments(
    sigma: "GibbsProductDensityOperator | ProductDensityOperator",
    k: "Operator",
) -> Tuple[Operator, complex, float]:
    r"""Return :math:`\hat F = k + \ln\sigma`, its average and its variance."""
    f_hat = k + sigma.logm()
    if not isinstance(f_hat, QuadraticFormOperator):
        # simplifying a quadratic form would rebuild its modes
        f_hat = f_hat.simplify()
    if isinstance(sigma, GibbsProductDensityOperator):
        sigma = sigma.to_product_state()
    if isinstance(sigma, ProductDensityOperator):
        mean_f = cast(complex, sigma.expect(f_hat))
        var_f = _local_variance(sigma, f_hat)
    else:
        mean_f, mean_fsq = cast(np.ndarray, sigma.expect([f_hat, f_hat**2]))
        var_f = float(np.real(mean_fsq - mean_f**2))
    return f_hat, mean_f, var_f


def _flatten_sum(operator: Operator) -> list:
    """List of the non-sum terms of (possibly nested) sums, e.g. one-body operators split by site."""
    if isinstance(operator, SumOperator):
        return [leaf for term in operator.terms for leaf in _flatten_sum(term)]
    return [operator]


def _local_variance(sigma: ProductDensityOperator, f_hat: Operator) -> float:
    r"""Variance of ``f_hat`` in a product state, using locality.

    Writing :math:`\hat F=\sum_a t_a` as a sum of terms with supports
    :math:`S_a`, the variance is
    :math:`\sum_{a,b}\left(\langle t_a t_b\rangle-\langle t_a\rangle\langle t_b\rangle\right)`,
    and the covariance vanishes exactly in a product state when
    :math:`S_a\cap S_b=\emptyset`. Sums of one and two-body terms are handled
    by :func:`_two_body_variance`, at a cost linear in the number of terms.
    Otherwise only the pairs of terms that share a site are evaluated, so both
    the time and the memory scale linearly with the number of sites for
    short-range ``f_hat`` (squaring the whole sum scales quadratically).
    """
    if isinstance(f_hat, QuadraticFormOperator):
        variance = quadratic_form_variance(sigma, f_hat)
        if variance is not None:
            return variance
        f_hat = f_hat.as_sum_of_products()
    split = split_coupling(f_hat)
    if split is not None:
        coupling, rest = split
        # one-site fluctuations, including the mean field of the couplings
        local_terms = list(rest)
        field = coupling.mean_field(coupling.local_means(sigma))
        for site, matrix in field.items():
            qobj = Qobj(matrix, dims=[[len(matrix)], [len(matrix)]])
            local_terms.append(LocalOperator(site, qobj, coupling.system))
        one_body = _two_body_variance(sigma, local_terms)
        assert one_body is not None
        return one_body + coupling.fluctuation_variance(sigma)
    terms = _flatten_sum(f_hat)
    if any(isinstance(term, CouplingOperator) for term in terms):
        terms = _flatten_sum(
            SumOperator(
                tuple(
                    (
                        term.as_sum_of_products()
                        if isinstance(term, CouplingOperator)
                        else term
                    )
                    for term in terms
                ),
                f_hat.system,
            )
        )
    variance = _two_body_variance(sigma, terms)
    if variance is not None:
        return variance
    by_site: Dict[Any, list] = {}
    for idx, term in enumerate(terms):
        for site in term.acts_over():
            by_site.setdefault(site, []).append(idx)
    pairs = sorted(
        {(i, j) for members in by_site.values() for i in members for j in members}
    )
    if not pairs:
        return 0.0
    means = [complex(sigma.expect(term)) for term in terms]
    var = 0.0
    for i, j in pairs:
        var += complex(sigma.expect(terms[i] * terms[j])) - means[i] * means[j]
    return float(np.real(var))


def _two_body_variance(sigma: ProductDensityOperator, terms: list) -> Optional[float]:
    r"""Variance in a product state of a sum of one and two-body terms.

    The part of each two-site block ``h_ij`` which averages to zero on both
    sites,

    .. math::

        B_{ij} = h_{ij} - a_i - a_j + \langle h_{ij}\rangle,
        \qquad a_i={\rm Tr}_j[\sigma_j h_{ij}],

    is uncorrelated with the one-site operators and with the other pairs, so
    :math:`\operatorname{Var}=\sum_i {\rm Var}(h_i+\sum_j a_i)
    +\sum_{i<j}\langle B_{ij}^2\rangle`.
    The cost is linear in the number of terms, while evaluating the pairs of
    terms that share a site grows as :math:`N^3` for all-to-all interactions.

    Return ``None`` if some term acts on more than two sites.
    """
    by_support: Dict[tuple, list] = {}
    for term in terms:
        support = tuple(sorted(term.acts_over()))
        if len(support) > 2:
            return None
        if support:
            by_support.setdefault(support, []).append(term)

    rhos: Dict[str, np.ndarray] = {}
    local: Dict[str, np.ndarray] = {}

    def rho(site):
        if site not in rhos:
            rhos[site] = _to_array(sigma.site_factors[site])
        return rhos[site]

    def add_local(site, matrix):
        local[site] = local[site] + matrix if site in local else matrix

    variance: complex = 0.0
    for support, members in by_support.items():
        full_terms = [term.to_qutip(support).full() for term in members]
        matrix = sum(full_terms, np.zeros_like(full_terms[0]))
        if len(support) == 1:
            add_local(support[0], matrix)
            continue
        rho_i, rho_j = rho(support[0]), rho(support[1])
        dim_i, dim_j = rho_i.shape[0], rho_j.shape[0]
        block = matrix.reshape(dim_i, dim_j, dim_i, dim_j)
        a_i = np.einsum("abcd,db->ac", block, rho_j)
        a_j = np.einsum("abcd,ca->bd", block, rho_i)
        add_local(support[0], a_i)
        add_local(support[1], a_j)
        mean = np.einsum("ab,ba->", rho_i, a_i)
        fluct = matrix - np.kron(a_i, np.eye(dim_j)) - np.kron(np.eye(dim_i), a_j)
        fluct += mean * np.eye(dim_i * dim_j)
        variance += np.einsum("ij,ji->", np.kron(rho_i, rho_j) @ fluct, fluct)

    for site, matrix in local.items():
        rho_i = rho(site)
        delta = matrix - np.einsum("ab,ba->", rho_i, matrix) * np.eye(len(rho_i))
        variance += np.einsum("ij,ji->", rho_i @ delta, delta)
    return float(np.real(variance))


def compute_free_energy(
    state: Optional[ProductDensityOperator], ham: Operator
) -> float:
    r"""Estimate the variational free energy of ``ham`` from an approximate state.

    Delegates to
    :meth:`~qalma.operators.states.DensityOperatorMixin.variational_free_energy`.
    Kept as a module-level function for backwards compatibility.

    Parameters
    ----------
    state : ProductDensityOperator
        The trial (approximate) state :math:`\sigma`.  If ``None``, the
        fully mixed state is used.
    ham : Operator
        The generator :math:`H` of the target Gibbs state
        :math:`\rho \propto e^{-H}`.

    Returns
    -------
    float
        :math:`\mathrm{Tr}[\sigma\,(H + \log\sigma)]`.

    """
    if state is None:
        state = ProductDensityOperator({}, system=ham.system)
    return state.variational_free_energy(ham)


# Methods of ``scipy.optimize.minimize`` (compared in lower case) according to
# the derivatives that they use. The rest of the methods do not use derivatives.
_GRADIENT_METHODS = frozenset(
    {"bfgs", "cg", "l-bfgs-b", "tnc", "slsqp", "trust-constr"}
)
_HESSIAN_METHODS = frozenset(
    {"newton-cg", "dogleg", "trust-ncg", "trust-krylov", "trust-exact"}
)


def _build_kernel(
    ham: Operator, generators: Tuple[Operator, ...], k0: Optional[Operator]
) -> Optional[ProductStateKernel]:
    """Build the vectorized kernel of the free energy, if it is possible.

    Return ``None`` if the problem has operators that the kernel cannot
    represent. The generic evaluation through the operator algebra gives the
    same results, only more slowly, so this is not an approximation.
    """
    try:
        return ProductStateKernel.from_operators(ham, generators, k0)
    except UnsupportedOperatorError as exc:
        logger.info("%s Using the generic evaluation of the free energy.", exc)
        return None


def _derivative_options(
    kernel: ProductStateKernel, method: Optional[str]
) -> Dict[str, Any]:
    """Return the analytic derivatives that ``method`` can use."""
    if method is None:
        return {"jac": kernel.gradient}
    if not isinstance(method, str):
        return {}
    name = method.lower()
    if name in _HESSIAN_METHODS:
        return {"jac": kernel.gradient, "hess": kernel.hessian}
    if name in _GRADIENT_METHODS:
        return {"jac": kernel.gradient}
    return {}


def mf_quadratic_form_exponential(
    qf_op: QuadraticFormOperator,
    num_fields: int = 1,
    method: Optional[str] = None,
    callback_optimizer: Optional[Callable] = None,
    ham: Optional[Operator] = None,
) -> ProductDensityOperator:
    """Approximate `exp(-qf_op)` as `exp(-h_mf)`.

    Here

    .. math::

        h_mf = k_0 + sum_a phi_a q_a.

    Parameters
    ----------
    qf_op : QuadraticFormOperator
        The generator of the target state state exp(-qf_op).
    num_fields : int, optional
        The number of terms of terms of qf_op to be kept in the approximation.
        The default is 1.
    method : Optional[str], optional
        The numerical optimization method, as in
        :func:`scipy.optimize.minimize`. The default is None (BFGS).
        The free energy, its gradient and (for the methods that use it) its
        Hessian are evaluated by
        :class:`~qalma.meanfield.product_kernel.ProductStateKernel`, unless
        the Hamiltonian has operators that the kernel does not support.
    callback_optimizer : Callable, optional
        The callback function to be called on each evaluation.
        The default is None.

    ham: Operator
        The operator to be used as the reference.

    Returns
    -------
    ProductDensityOperator
        The approximated state.

    """

    def build_test_state(coeffs: np.ndarray) -> ProductDensityOperator:
        """Build the test state from the coefficients."""
        terms = tuple((coef * gen for coef, gen in zip(coeffs, generators)))
        if k0 is not None:
            terms = (k0,) + terms
        k = OneBodyOperator(terms, qf_op.system).tidyup().simplify()
        sigma_k = GibbsProductDensityOperator(k)
        return sigma_k.to_product_state()

    def test_state_re(coeffs: np.ndarray) -> float:
        """Target function.

        Computes the relative entropy relative to the gibbs state
        exp(-ham)
        """
        test_state: ProductDensityOperator = build_test_state(coeffs)
        return compute_free_energy(test_state, hamiltonian)

    # Trim terms with positive weights and keep at most
    # num_fields of the remaining
    # terms, in a way that exp(-qf_op')~ exp(-qf_op)

    qf_op = -reduced_quadratic_form_operator(-qf_op, num_fields)
    hamiltonian: Operator = ham or qf_op.as_sum_of_products()

    # Linear term
    k0 = qf_op.linear_term
    if k0:
        k0 = k0.tidyup() or None

    generators = qf_op.basis
    logger.info("using %s generators", len(generators))
    if len(generators) == 0:
        logger.info(
            ("No 2-body terms found. Using the linear term as reference state.")
        )
        if k0:
            return GibbsProductDensityOperator(k0).to_product_state()

        return ProductDensityOperator({}, system=qf_op.system)

    # Now, optimize the relative entropy over states of the form
    # sigma = exp(-k0 - sum_a phi_a Q_a). The free energy and its analytic
    # gradient are evaluated with arrays (see ProductStateKernel), which is
    # orders of magnitude faster than building the state with operators and
    # estimating the gradient by finite differences.
    kernel = _build_kernel(hamiltonian, generators, k0)
    objective: Callable[[np.ndarray], float] = test_state_re
    options: Dict[str, Any] = {}
    if kernel is not None:
        objective = kernel.free_energy
        options = _derivative_options(kernel, method)

    # Generate a initial guess for the coefficients.
    phis = 2 * _random_sample(len(generators)) - 1
    try:
        result = _minimize(
            objective, phis, method=method, callback=callback_optimizer, **options
        )
        phis = result.x
    except ValueError as val_exc:
        logger.info("Optimization failed with exception %s", val_exc)

    sigma_ref = build_test_state(phis)
    return sigma_ref


def reduced_quadratic_form_operator(
    qf_op: QuadraticFormOperator, num_terms: int
) -> QuadraticFormOperator:
    """Build a new quadratic form operator keeping only positive weights.

    Parameters
    ----------
    qf_op: QuadraticFormOperator
         the quadratic form.
    num_terms: int
         number of generators to keep.

    Returns
    -------
    QuadraticFormOperator
        A new :class:`~qalma.operators.quadratic.QuadraticFormOperator`
        keeping only the ``num_terms`` largest positive weights (and the
        weights degenerate with the smallest one kept), rescaled so all
        weights equal 1.

    """
    assert num_terms > 0, f"num_terms must be an integer number >0. Got {num_terms}."
    weights, basis = qf_op.weights, qf_op.basis
    if len(weights) == 0:
        return qf_op
    num_terms = min(len(weights), num_terms)
    # If there are enough positive terms, the minimal
    # weight is the weight of the `num_terms`-th weight.
    # If that term is not positive, the minimal weight is 0.
    min_weight = max(0, sorted(weights)[-num_terms])
    # Weights that are degenerate with it (up to round-off) are also kept.
    threshold = min_weight * (1 - DEGENERACY_RTOL) if min_weight > 0 else 0
    generators = tuple(
        (
            basis_op * (weight**0.5)
            for weight, basis_op in zip(weights, basis)
            if weight >= threshold
        )
    )
    return QuadraticFormOperator(
        generators,
        tuple((1 for i in generators)),
        qf_op.system,
        qf_op.linear_term,
        qf_op.offset,
    )


class _ArrayState:
    """A product state as a list of local matrices.

    ``operator`` keeps the object that the matrices come from (if any), so
    that it is returned unchanged if the state is not modified, and it is
    created from the matrices only if it is requested. ``generators`` are the
    matrices ``K_i`` of ``rho_i = exp(-K_i)/Z_i``, ``alpha`` is the last step
    of the damped self-consistent iteration and ``search`` keeps the
    diagonalizations of the states, if they are known.
    """

    def __init__(
        self,
        rhos: Sequence[np.ndarray],
        operator: Optional[ProductDensityOperator] = None,
        generators: Optional[Sequence[np.ndarray]] = None,
        alpha: float = 1.0,
        search: Optional[SearchState] = None,
    ):
        self.rhos = list(rhos)
        self.operator = operator
        self.generators = generators
        self.alpha = alpha
        self.search = search


class _OperatorBackend:
    """Self-consistent loop using the operator algebra.

    It is the general implementation. It evaluates the free energy with
    :func:`compute_free_energy` and the step with
    :func:`~qalma.projections.n_body_projection`.
    """

    def __init__(self, ham: Operator, sigma_ref: Optional[ProductDensityOperator]):
        self.ham = ham
        if sigma_ref is None:
            sigma_ref = ProductDensityOperator({}, system=ham.system)
        self.initial: Any = sigma_ref

    def free_energy(self, state: Any) -> float:
        """Return the free energy of ``state``."""
        return compute_free_energy(state, self.ham)

    def step(self, state: Any) -> Any:
        """Return the state of the next self-consistent step."""
        gen_sc = n_body_projection(self.ham, n_max=1, sigma=state).hermitian_part()
        return GibbsProductDensityOperator(gen_sc).to_product_state()

    def as_operator(self, state: Any) -> ProductDensityOperator:
        """Return ``state`` as an operator."""
        return cast(ProductDensityOperator, state)

    def self_consistent_loop(
        self, max_steps: int, callback: Optional[Callable]
    ) -> Tuple[ProductDensityOperator, float]:
        """Run the self-consistent loop, and return the operator and its F."""
        state, free_energy = _self_consistent_loop(
            self, self.initial, max_steps, callback
        )
        return self.as_operator(state), free_energy


class _ArrayBackend(_OperatorBackend):
    """Self-consistent loop using :class:`ProductStateKernel`.

    It gives the same results as :class:`_OperatorBackend`, much faster.
    """

    def __init__(
        self,
        kernel: ProductStateKernel,
        system: Any,
        initial: _ArrayState,
    ):
        self.kernel = kernel
        self.system = system
        self.initial = initial

    @classmethod
    def build(
        cls, ham: Operator, sigma_ref: Optional[ProductDensityOperator]
    ) -> Optional["_ArrayBackend"]:
        """Build the backend, or return ``None`` if it cannot represent the problem.

        The generic implementation is then used. It happens if the kernel
        does not support some operator in ``ham``, or if ``sigma_ref`` is
        not a product state with unit weight.
        """
        kernel = _build_kernel(ham, (), None)
        if kernel is None:
            return None
        initial = _array_state(ham, sigma_ref)
        if initial is None:
            return None
        return cls(kernel, ham.system, initial)

    def _search_state(self, state: Any) -> SearchState:
        """Return the diagonalized state, computing it if necessary."""
        if state.search is None:
            state.search = self.kernel.search_state(state.rhos, state.generators)
        return cast(SearchState, state.search)

    def free_energy(self, state: Any) -> float:
        """Return the free energy of ``state``."""
        return self._search_state(state).free_energy

    def step(self, state: Any) -> Any:
        """Return the state of the next damped self-consistent step.

        The step is the full self-consistent one, reduced (with the Armijo
        condition) if it does not decrease the free energy enough. The
        size of the step may grow again in the next iteration.
        """
        current = self._search_state(state)
        new, alpha, _ = self.kernel.search_step(current, min(1.0, 2.0 * state.alpha))
        if new is current:
            return state
        return _ArrayState(self.kernel.search_rhos(new), None, None, alpha, new)

    def as_operator(self, state: Any) -> ProductDensityOperator:
        """Return ``state`` as an operator."""
        if state.operator is None:
            dims = self.system.dimensions
            # Hand over the QuTiP factors, so that the first operation of
            # the state does not have to convert them.
            factors = {
                name: Qobj(rho, dims=[[dims[name]], [dims[name]]])
                for name, rho in zip(self.system.sites, state.rhos)
            }
            state.operator = ProductDensityOperator(
                factors,
                system=self.system,
                normalized=True,
                _qutip_factors=factors,
            )
        return state.operator


def _array_state(
    ham: Operator, sigma_ref: Optional[ProductDensityOperator]
) -> Optional[_ArrayState]:
    """Return the local matrices of ``sigma_ref``, or ``None`` if not possible."""
    system = ham.system
    names = list(system.sites)
    if sigma_ref is None:
        dims = system.dimensions
        mixed = [np.eye(dims[name], dtype=complex) / dims[name] for name in names]
        return _ArrayState(mixed, ProductDensityOperator({}, system=system))
    reference = sigma_ref
    if hasattr(reference, "to_product_state"):
        reference = reference.to_product_state()
    if not isinstance(reference, ProductDensityOperator):
        return None
    if abs(reference.prefactor - 1.0) > 1e-12:
        return None
    factors = reference.site_factors
    if any(name not in factors for name in names):
        return None
    return _ArrayState([np.asarray(factors[name]) for name in names], sigma_ref)


def _self_consistent_loop(
    backend: _OperatorBackend,
    state: Any,
    max_steps: int,
    callback: Optional[Callable],
) -> Tuple[Any, float]:
    """Self-consistent loop shared by the backends. See :func:`self_consistent_mf`."""
    rel_entropy = backend.free_energy(state)
    converged = False
    increased = False
    n_steps = 0
    delta = 0.0
    tolerance = QALMA_TOLERANCE * max(1.0, abs(float(np.real(rel_entropy))))
    for curr_step in range(max_steps):
        new_state = backend.step(state)
        new_rel_entropy = backend.free_energy(new_state)
        n_steps = curr_step + 1
        if callback is not None:
            callback(backend.as_operator(state), rel_entropy, curr_step)

        delta = float(np.real(new_rel_entropy - rel_entropy))
        tolerance = QALMA_TOLERANCE * max(1.0, abs(float(np.real(rel_entropy))))
        if abs(delta) < tolerance:
            converged = True
            break
        if delta > 10 * tolerance:
            increased = True
            break
        rel_entropy = new_rel_entropy
        state = new_state

    if not converged:
        if n_steps == 0:
            reason = "no step was performed"
        elif increased:
            reason = f"the free energy increased by {delta:.3e}"
        else:
            reason = f"the last change of the free energy was {delta:.3e}"
        logger.warning(
            "self consistent mean field failed to converge after %d steps: %s "
            "(tolerance %.3e).",
            n_steps,
            reason,
            tolerance,
        )
    return state, rel_entropy


def self_consistent_mf(
    ham: Operator,
    sigma_ref: Optional[ProductDensityOperator] = None,
    max_steps: int = 10,
    callback: Optional[Callable] = None,
) -> Tuple[ProductDensityOperator, float]:
    """Build a self-consistent approximation of :math:`e^{-H}`.

    Starting from ``sigma_ref``, compute an approximation of :math:`e^{-H}`
    following a self-consistent mean-field algorithm.

    Parameters
    ----------
    ham : Operator
        The generator of the exact state :math:`\\rho = e^{-H}`.
    sigma_ref : ProductDensityOperator, optional
        The initial state to begin the self-consistent loop.
        Defaults to the fully mixed state.
    max_steps : int, optional
        Maximum number of self-consistent steps (default 10).
    callback : Callable, optional
        Called on each self-consistent round with signature
        ``callback(sigma, rel_entropy, step)``.

    Returns
    -------
    tuple
        A pair ``(sigma, rel_entropy)`` where ``sigma`` is the
        :class:`~qalma.operators.states.product.ProductDensityOperator`
        that approximates :math:`e^{-H}`, and ``rel_entropy`` is the
        corresponding free energy.

    Notes
    -----
    The step of the loop is :math:`K_i \\to h_i`, where :math:`h_i` is the
    mean-field operator of the site :math:`i` in the current state. It is
    not a descent step in general: a full step can raise the free energy
    (for instance from the maximally mixed state in the chiral three-body
    model, where the loop used to stop at the initial state). With arrays,
    the step is damped, :math:`K_i \\to K_i + \\alpha (h_i - K_i)`, with
    an :math:`\\alpha` that satisfies the Armijo condition, found by
    quadratic interpolation and refined with the minimizer of the parabola
    (``ProductStateKernel.self_consistent_search``), and the free energy
    decreases at every step. The operator implementation, used if the
    Hamiltonian has operators that the kernel does not support (or blocks of
    more than six sites), takes full steps.

    The loop stops when the free energy changes by less than
    ``QALMA_TOLERANCE * max(1, |F|)``. The tolerance is relative because the
    rounding noise of the free energy grows with its magnitude (about one unit
    in the last place of ``F``, ``~1e-12`` for ``|F| ~ 5000``, as in a low
    temperature state of a few dozen sites), and an absolute tolerance could
    then never be met. A warning is logged if the loop ends because of
    ``max_steps`` or because the free energy increases (beyond ten times the
    tolerance); in the latter case the last state that did not worsen it is
    returned.
    """
    backend: _OperatorBackend
    array_backend = _ArrayBackend.build(ham, sigma_ref)
    if array_backend is not None:
        backend = array_backend
    else:
        logger.warning(
            "The self consistent mean field uses the operator algebra, which "
            "takes full steps: the free energy is not guaranteed to decrease "
            "at every step."
        )
        backend = _OperatorBackend(ham, sigma_ref)
    return backend.self_consistent_loop(max_steps, callback)


def _candidate_with_arrays(
    backend: _ArrayBackend,
    state: _ArrayState,
    numfields: int,
    method: Optional[str],
    callback_optimizer: Optional[Callable],
) -> _ArrayState:
    """Build the variational candidate around ``state`` using arrays.

    It is the array version of the projection of the Hamiltonian to a
    quadratic form relative to ``state``, followed by
    :func:`mf_quadratic_form_exponential`.
    """
    kernel = backend.kernel
    generators, k0 = kernel.reference_generators(state.rhos, numfields)
    logger.info("using %s generators", len(generators))
    if not generators:
        logger.info("No 2-body terms found. Using the linear term as reference state.")
        dims = kernel._dims  # pylint: disable=protected-access
        local_k = [k0.get(site, np.zeros((dim, dim))) for site, dim in enumerate(dims)]
        return _ArrayState(kernel.gibbs_states(local_k))
    family = kernel.with_generators(generators, k0)
    phis = 2 * _random_sample(len(generators)) - 1
    try:
        result = _minimize(
            family.free_energy,
            phis,
            method=method,
            callback=callback_optimizer,
            **_derivative_options(family, method),
        )
        phis = result.x
    except ValueError as val_exc:
        logger.info("Optimization failed with exception %s", val_exc)
    return _ArrayState(family.local_states(phis))


def _variational_quadratic_mfa_arrays(
    backend: _ArrayBackend,
    numfields: int,
    its: int,
    method: Optional[str],
    callback_optimizer: Optional[Callable],
    max_self_consistent_steps: int,
    callback_self_consistent_step: Optional[Callable],
) -> ProductDensityOperator:
    """Run the loop of :func:`variational_quadratic_mfa` using arrays."""
    sigma_ref: _ArrayState = backend.initial
    current = backend.free_energy(sigma_ref)
    for _ in range(its):
        changed = False
        candidate = _candidate_with_arrays(
            backend, sigma_ref, numfields, method, callback_optimizer
        )
        rel_s = backend.free_energy(candidate)
        if rel_s < current:
            changed = True
            sigma_ref = candidate
            current = rel_s

        # Improve the solution by a self-consistent round
        candidate, rel_s = _self_consistent_loop(
            backend,
            sigma_ref,
            max_self_consistent_steps,
            callback_self_consistent_step,
        )
        if rel_s < current:
            changed = True
            logger.info("  self consistent attempt-> S_rel=%.6f.", current)
            sigma_ref = candidate
            current = rel_s

        if backend.kernel.max_block_size <= 2 or not changed:
            break
    return backend.as_operator(sigma_ref)


def variational_quadratic_mfa(
    ham: Operator,
    system: Optional[SystemDescriptor] = None,
    numfields: int = DEFAULT_MAX_NUMBER_OF_FIELDS,
    sigma_ref: Optional[ProductDensityOperator] = None,
    **kwargs,
) -> ProductDensityOperator:
    r"""
    Build a variational meanfield approximation based on 2-body projections.

    Find the Mean field approximation for the exponential
    of an operator using a variational algorithm.

    At the end, improve the solution in a self-consistent
    way, looking for a fixed point of the one-body projection.

    Decompose ham as a quadratic form

    .. code-block:: python

        ham = sum_a w_a Q_a^2 + L + delta_ham

    Then keep ``numfields`` terms of the sum with maximal weights,
    and look for a variational mean field state

    .. code-block:: python

        sigma \propto exp(-\sum_a phi_a Q_a + L)

    for real values of ``phi_a``.

    Parameters
    ----------
    ham : Operator or qutip.Qobj
        The generator of the exact state rho=exp(-ham).
    system : SystemDescriptor, optional
        The system. It is used only if ``ham`` is a QuTiP operator, whose
        tensor factors are the sites of ``system`` in their order. If ``ham``
        is an :class:`Operator`, ``system`` is ignored and the system is
        ``ham.system``.
    numfields : int, optional
        The minimal number of *fields* $\phi_a$ to be included in the
        optimization. If there are several generators of the quadratic form
        with the same weight as the last one kept (a degenerate multiplet, as
        in models with SU(2) symmetry), ``numfields`` is extended to include
        all of them, so that the result does not depend on how the
        diagonalizer orders the members of the multiplet. Weights that differ
        by less than a relative ``1e-8`` are considered equal. If ``numfields``
        is ``0``, the function just does a self consistent search.
        The default is ``DEFAULT_MAX_NUMBER_OF_FIELDS`` (6).
    sigma_ref : DensityOperatorProtocol, optional
        The initial reference state to project `ham` to a quadratic form.
        The default is None, which is the maximally mixed state. The result
        is never worse (in free energy) than this state: a candidate is
        accepted only if it improves on the best state found so far,
        starting with the reference state.
    its : int, optional
        Maximum number of recursive rounds. If the operator is already a
        2-body operator, ``its`` is set to 1. The default is 1.
    method : Optional[str], optional
        The method used in the numeric optimization. The default is None.
    callback_optimizer : Callable, optional
        Callback function called on each evaluation of the optimizer.
        The default is None.
    max_self_consistent_steps : int, optional
        Maximum number of self-consistent steps used to improve the solution.
        The default is 10.
    callback_self_consistent_step : Callable, optional
        Function called on each self-consistent round. The default is None.

    Returns
    -------
    ProductDensityOperator
        The product state that minimises the variational free energy
        :math:`F[\sigma] = \mathrm{Tr}[\sigma(H + \log\sigma)]`
        within the family of quadratic mean-field states with
        ``numfields`` auxiliary fields, plus the ones that complete a
        degenerate multiplet.

    """
    ham, system = _as_operator(ham, system)
    sigma_candidate: ProductDensityOperator
    its: int = kwargs.get("its", 1)
    method: Optional[str] = kwargs.get("method", None)
    callback_optimizer = kwargs.get("callback_optimizer", None)
    max_self_consistent_steps: int = kwargs.get("max_self_consistent_steps", 10)
    callback_self_consistent_step = kwargs.get("callback_self_consistent_step", None)
    ham = ham.hermitian_part()

    if sigma_ref is not None and hasattr(sigma_ref, "to_product_state"):
        sigma_ref = sigma_ref.to_product_state()

    if isinstance(ham, OneBodyOperator):
        return GibbsProductDensityOperator(ham.hermitian_part()).to_product_state()

    if numfields == 0:
        sigma, _ = self_consistent_mf(
            ham, sigma_ref, max_steps=max_self_consistent_steps
        )
        return sigma

    backend = _ArrayBackend.build(ham, sigma_ref)
    if backend is not None:
        return _variational_quadratic_mfa_arrays(
            backend,
            numfields,
            its,
            method,
            callback_optimizer,
            max_self_consistent_steps,
            callback_self_consistent_step,
        )

    # A candidate is accepted only if it improves the reference state. If
    # there is no reference, it is the maximally mixed state.
    current_rel_entropy = compute_free_energy(sigma_ref, ham)

    for _ in range(its):
        # We start by projecting the generator `ham` to the two-body sector
        # relative to `sigma_ref`:
        changed = False

        ham_proj = n_body_projection(ham, n_max=2, sigma=sigma_ref).hermitian_part()
        if isinstance(ham_proj, OneBodyOperator):
            sigma_candidate = GibbsProductDensityOperator(ham_proj).to_product_state()
        else:
            # Now, write the projected operator as a QuadraticFormOperator
            # ham_proj = k_0 + sum_a w_a Q_a^2
            # with |Q_a|_{infty}=1 and
            # w_1 <= w_2 <=... <=w_l < 0 <= w_{k+1} <= ... w_n
            qf_op: QuadraticFormOperator = build_quadratic_form_from_operator(
                ham_proj,
                isherm=True,
                sigma_ref=sigma_ref,
                sort_fn=lambda x: x,
                count=numfields,
                extend_degenerate=True,
            )
            # ``qf_op`` has already the modes selected by the weights of the
            # quadratic form (``numfields`` and the degenerate ones). They must
            # not be truncated again by the weights normalized with the norm of
            # each generator, which are not degenerate inside a multiplet.
            sigma_candidate = mf_quadratic_form_exponential(
                qf_op, max(1, len(qf_op.basis)), method, callback_optimizer, ham
            )

        rel_s = compute_free_energy(sigma_candidate, ham)
        if rel_s < current_rel_entropy:
            changed = True
            sigma_ref = sigma_candidate
            current_rel_entropy = rel_s

        # Improve the solution by a self-consistent round
        sigma_candidate, rel_s = self_consistent_mf(
            ham,
            sigma_ref,
            max_steps=max_self_consistent_steps,
            callback=callback_self_consistent_step,
        )
        if rel_s < current_rel_entropy:
            changed = True
            logger.info("  self consistent attempt-> S_rel=%.6f.", current_rel_entropy)
            sigma_ref = sigma_candidate
            current_rel_entropy = rel_s

        if ham_proj is ham or not changed:
            break

    if sigma_ref is None:
        return ProductDensityOperator({}, system=ham.system)
    if hasattr(sigma_ref, "to_product_state"):
        sigma_ref = sigma_ref.to_product_state()
    return cast(ProductDensityOperator, sigma_ref)
