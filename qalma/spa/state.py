r"""Gibbs state in the SPA or SPA+RPA approximation.

:class:`SPAGibbsDensityOperator` is the state
:math:`\rho=\lambda e^{-K}/\mathrm{Tr}(e^{-K})` of a generator :math:`K` of one
and two sites, whose partition function and expectation values are evaluated
with the static path approximation (SPA) or the SPA+RPA (CSPA) of
:mod:`qalma.spa`. It is a :class:`~qalma.operators.states.gibbs.GibbsDensityOperator`
(the generator is stored, not the matrix), so it can be used where a Gibbs
state is expected, but

* ``free_energy`` is :math:`-\ln Z` of the approximation;
* ``expect`` is the derivative of :math:`\ln Z` along the observable, so it is
  consistent with the approximation (it includes the RPA fluctuations), and
  works for operators of one and two sites;
* the reduced states are not available: ``reduce``, ``partial_trace`` and
  ``to_qutip`` raise ``NotImplementedError``. The SPA does not build the
  density matrix of a subsystem, only the partition function and its
  derivatives.
"""

from typing import Any, Dict, Iterable, Optional, Tuple, Union, cast

import numpy as np

from qalma.operators.basic import Operator
from qalma.operators.product import ScalarOperator
from qalma.operators.quadratic import QuadraticFormOperator
from qalma.operators.states.gibbs import GibbsDensityOperator
from qalma.operators.states.register_ops._gibbs import _inherit_gibbs_arithmetic
from qalma.spa.lattice import SPALattice
from qalma.spa.results import SPAResult

__all__ = ["SPAGibbsDensityOperator"]

_NOT_AVAILABLE = (
    "The SPA gives the partition function and the expectation values of "
    "operators of one and two sites, but not the reduced density matrices. "
    "Use `expect`, or a GibbsDensityOperator with the same generator for the "
    "reduced states."
)


class SPAGibbsDensityOperator(GibbsDensityOperator):
    r"""Gibbs state :math:`\rho=\lambda e^{-K}/\mathrm{Tr}(e^{-K})` in the SPA.

    The generator :math:`K` (for a Hamiltonian :math:`H`, :math:`K=\beta H`)
    must have terms of one and two sites only. The integral over the static
    fields is controlled by ``numfields`` and ``points`` (see
    :meth:`qalma.spa.integration.SPAIntegrator.log_partition`).

    Parameters
    ----------
    k : Operator
        The generator :math:`K`, Hermitian, with terms of one and two sites.
    prefactor : float, default=1
        Positive weight :math:`\lambda` of the state.
    rpa : bool, default=True
        Include the RPA (the CSPA). If ``False``, the SPA.
    points : int, default=61
        Points of the grid of each integrated static field.
    numfields : int, optional
        Number of static fields that are integrated (the modes of largest
        weight). By default all of them.
    system : SystemDescriptor, optional
        System of the state. By default, the one of ``k``.

    Attributes
    ----------
    rpa, points, numfields :
        The options of the approximation.

    Examples
    --------
    >>> from qalma.model import build_spin_chain
    >>> from qalma.spa import SPAGibbsDensityOperator
    >>> system = build_spin_chain(4, field=0.3)
    >>> state = SPAGibbsDensityOperator(
    ...     system.global_operator("Hamiltonian"), points=11
    ... )
    >>> bool(state.free_energy < 0)
    True
    """

    def __init__(
        self,
        k: Operator,
        prefactor: float = 1.0,
        rpa: bool = True,
        points: int = 61,
        numfields: Optional[int] = None,
        system=None,
    ):
        super().__init__(k, system=system, prefactor=prefactor)
        self.rpa = rpa
        self.points = points
        self.numfields = numfields
        self._model: Optional[SPALattice] = None
        self._result: Optional[SPAResult] = None

    # ------------------------------------------------------------------
    # Approximation
    # ------------------------------------------------------------------

    @property
    def model(self) -> SPALattice:
        r"""The :class:`~qalma.spa.lattice.SPALattice` of the generator, at :math:`\beta=1`."""
        if self._model is None:
            self._model = SPALattice.from_operator(self.k)
        return self._model

    def _options(self, **overrides) -> Dict[str, Any]:
        options = {"rpa": self.rpa, "points": self.points}
        if self.numfields is not None:
            options["numfields"] = self.numfields
        options.update(overrides)
        return options

    @property
    def spa_result(self) -> SPAResult:
        r"""The :math:`\ln\mathrm{Tr}\,e^{-K}` of the approximation (cached)."""
        if self._result is None:
            self._result = self.model.log_partition(1.0, **self._options())
        return self._result

    def normalize(self) -> Operator:
        r"""Compute :math:`\ln Z`; the generator is not modified.

        The normalization is kept apart (see :meth:`logm`).
        """
        if not self.normalized:
            self._free_energy = -float(self.spa_result.log_z)
            self.normalized = True
        return self

    @property
    def free_energy(self) -> float:
        r"""Free energy :math:`F=-\ln Z` of the approximation."""
        self.normalize()
        return self._free_energy

    @free_energy.setter
    def free_energy(self, value):
        self._free_energy = value

    def logm(self) -> Operator:
        r"""Return :math:`\log\rho=-K-\ln Z` (with the :math:`\ln Z` of the SPA)."""
        self.normalize()
        return -self.k + ScalarOperator(-float(self.spa_result.log_z), self.system)

    def variational_free_energy(self, ham: Operator) -> float:
        r"""Return :math:`\mathrm{Tr}[\rho(H+\ln\rho)]=\langle H-K\rangle-\ln Z`."""
        self.normalize()
        return (
            float(np.real(cast(complex, self.expect(ham - self.k)))) + self._free_energy
        )

    def _with_prefactor(self, prefactor: complex) -> "SPAGibbsDensityOperator":
        """Return a copy with another ``prefactor``, that shares the approximation."""
        result = SPAGibbsDensityOperator(
            self.k,
            prefactor=float(np.real(prefactor)),
            rpa=self.rpa,
            points=self.points,
            numfields=self.numfields,
            system=self.system,
        )
        # pylint: disable=protected-access
        result._model = self._model
        result._result = self._result
        result.normalized = self.normalized
        result._free_energy = self._free_energy
        return result

    def __truediv__(self, operand):
        if isinstance(operand, (int, float)) and operand > 0:
            return self._with_prefactor(self.prefactor / operand)
        return super().__truediv__(operand)

    # ------------------------------------------------------------------
    # Expectation values
    # ------------------------------------------------------------------

    def expect(
        self,
        obs: Union[Operator, Iterable],
        _local_states: Optional[Dict] = None,
        delta: float = 1e-3,
    ) -> Union[np.ndarray, dict, complex]:
        r"""Return the expectation values of operators of one and two sites.

        :math:`\langle A\rangle=-\partial_t\ln Z[K+tA]`, evaluated with a
        centered difference of step ``delta`` using the same approximation
        (``rpa``, ``points`` and ``numfields``). A Hermitian ``A`` needs two
        evaluations of :math:`\ln Z`; the others, four.

        Parameters
        ----------
        obs : Operator or dict or sequence
            The observable, or a dict or a sequence of observables.
        delta : float, default=1e-3
            Step of the finite difference, in the units of :math:`K`.

        Returns
        -------
        complex or ndarray or dict
            The values, multiplied by the ``prefactor`` of the state.

        Raises
        ------
        NotImplementedError
            If an observable has terms of three or more sites.
        """
        del _local_states
        if isinstance(obs, dict):
            return {name: self.expect(op, delta=delta) for name, op in obs.items()}
        if isinstance(obs, (tuple, list)):
            return np.array([self.expect(op, delta=delta) for op in obs])
        if isinstance(obs, QuadraticFormOperator):
            obs = obs.as_sum_of_products()
        obs = cast(Operator, obs).simplify()
        acts_over = obs.acts_over()
        if acts_over is not None and len(acts_over) == 0 and hasattr(obs, "prefactor"):
            return self.prefactor * obs.prefactor
        if obs.isherm:
            value: complex = self._hermitian_average(obs, delta)
        else:
            adjoint = obs.dag()
            real = ((obs + adjoint) * 0.5).simplify()
            imag = ((obs - adjoint) * (-0.5j)).simplify()
            value = self._hermitian_average(real, delta) + 1j * self._hermitian_average(
                imag, delta
            )
        return self.prefactor * value

    def _hermitian_average(self, observable: Operator, delta: float) -> float:
        r"""Return :math:`-\partial_t\ln Z[K+tA]` for a Hermitian ``A``."""
        model = self.model
        options = self._options()
        # The perturbation may lift null modes: they are not integrated.
        options.setdefault("numfields", model.n_fields)

        def build(step):
            try:
                return SPALattice.from_operator(self.k + step * observable)
            except ValueError as error:
                raise NotImplementedError(
                    "The SPA gives the expectation values of operators of one "
                    f"and two sites: {error}"
                ) from error

        # pylint: disable=protected-access
        return -float(model._derivative(build, 1.0, delta, **options))

    # ------------------------------------------------------------------
    # Not available
    # ------------------------------------------------------------------

    def partial_trace(self, sites, max_exact_sites: Optional[int] = None):
        """Not available: the SPA does not give reduced density matrices."""
        raise NotImplementedError(_NOT_AVAILABLE)

    def reduce(self, sites, state=None, **kwargs):
        """Not available: the SPA does not give reduced density matrices."""
        raise NotImplementedError(_NOT_AVAILABLE)

    def to_qutip(self, block: Optional[Tuple[str, ...]] = None):
        """Not available: the SPA does not give the density matrix."""
        raise NotImplementedError(_NOT_AVAILABLE)


_inherit_gibbs_arithmetic(SPAGibbsDensityOperator)
