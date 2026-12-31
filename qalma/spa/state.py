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
* ``reduce`` (and ``partial_trace``) gives the state of one or two sites,
  reconstructed with the Max-Ent principle from the expectation values of the
  operators of the block that are invariant under the symmetries of the state
  (:meth:`~SPAGibbsDensityOperator.tomography` gives the diagnostics). The SPA
  does not build density matrices: for more sites, and for ``to_qutip``,
  ``NotImplementedError`` is raised.
"""

from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union, cast

import numpy as np

from qalma.model import SystemDescriptor
from qalma.operators.basic import Operator
from qalma.operators.product import ScalarOperator
from qalma.operators.quadratic import QuadraticFormOperator
from qalma.operators.states.gibbs import GibbsDensityOperator
from qalma.projections.invariants import conserved_charges, invariant_operator_basis
from qalma.spa.lattice import SPALattice
from qalma.spa.results import SPAResult
from qalma.tomography import TomographyResult, maxent_tomography

__all__ = ["SPAGibbsDensityOperator"]

#: Largest number of sites of a reduced state: the SPA gives the expectation
#: values of operators of one and two sites.
MAXIMUM_REDUCED_SITES = 2

_TOO_MANY_SITES = (
    "The SPA gives the expectation values of operators of one and two sites, "
    "so it reconstructs the reduced states of at most {maximum} sites, and "
    "{count} were asked. Use a GibbsDensityOperator with the same generator "
    "for larger reduced states."
)

_NO_DENSE_STATE = (
    "The SPA does not give the density matrix of the whole system. Use "
    "`reduce` for the state of one or two sites, or `expect` for the "
    "expectation values."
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
    system : SystemDescriptor, optional
        System of the state. By default, the one of ``k``. As in
        :class:`~qalma.operators.states.gibbs.GibbsDensityOperator`, it is the
        second positional argument.
    prefactor : float, default=1
        Positive weight :math:`\lambda` of the state.
    rpa : bool, default=True
        Include the RPA (the CSPA). If ``False``, the SPA.
    points : int, default=61
        Points of the grid of each integrated static field.
    numfields : int, optional
        Number of static fields that are integrated (the modes of largest
        weight). By default all of them.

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
    ...     system.global_operator("Hamiltonian"), points=21
    ... )
    >>> bool(state.free_energy < 0)
    True
    """

    def __init__(
        self,
        k: Operator,
        system: Optional[SystemDescriptor] = None,
        prefactor: float = 1.0,
        rpa: bool = True,
        points: int = 61,
        numfields: Optional[int] = None,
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

    # ------------------------------------------------------------------
    # Expectation values
    # ------------------------------------------------------------------

    def expect(
        self,
        obs_objs: Union[Operator, Iterable],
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
        obs_objs : Operator or dict or sequence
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
        if isinstance(obs_objs, dict):
            return {name: self.expect(op, delta=delta) for name, op in obs_objs.items()}
        if isinstance(obs_objs, (tuple, list)):
            return np.array([self.expect(op, delta=delta) for op in obs_objs])
        if isinstance(obs_objs, QuadraticFormOperator):
            obs_objs = obs_objs.as_sum_of_products()
        obs_objs = cast(Operator, obs_objs).simplify()
        acts_over = obs_objs.acts_over()
        if (
            acts_over is not None
            and len(acts_over) == 0
            and hasattr(obs_objs, "prefactor")
        ):
            return self.prefactor * obs_objs.prefactor
        if obs_objs.isherm:
            value: complex = self._hermitian_average(obs_objs, delta)
        else:
            adjoint = obs_objs.dag()
            real = ((obs_objs + adjoint) * 0.5).simplify()
            imag = ((obs_objs - adjoint) * (-0.5j)).simplify()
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
    # Reduced states
    # ------------------------------------------------------------------

    def _block(self, sites) -> Tuple[str, ...]:
        """The sites of a reduction, in the order of the system."""
        if isinstance(sites, SystemDescriptor):
            sites = sites.sites
        order = {name: pos for pos, name in enumerate(self.system.sites)}
        unknown = [site for site in sites if site not in order]
        if unknown:
            raise ValueError(f"sites {unknown} are not in the system.")
        return tuple(sorted(set(sites), key=order.__getitem__))

    def tomography(
        self,
        sites,
        *,
        charges: Optional[Sequence[str]] = None,
        parities: Sequence[str] = (),
        time_reversal: bool = False,
        delta: float = 1e-3,
        tolerance: float = 1e-10,
        max_steps: int = 100,
    ) -> TomographyResult:
        r"""Reconstruct the state of one or two sites from its expectation values.

        The reduced state is the Max-Ent state that has the expectation values
        of the operators of the block that are invariant under the symmetries
        of the state (see
        :func:`~qalma.projections.invariants.invariant_operator_basis`),
        computed with :meth:`expect` and reconstructed with
        :func:`~qalma.tomography.maxent_tomography`. If the basis is complete
        and the state has the symmetry, the Max-Ent state is the
        reduced state itself. If the SPA state is not symmetric (the fields
        that are integrated are a subset, and the others are in a saddle
        point), the result is the symmetric state closest to it.

        Parameters
        ----------
        sites : iterable of str or SystemDescriptor
            The sites of the block, one or two.
        charges : sequence of str, optional
            Names of the local operators whose sum is conserved. By default,
            those among ``Sx``, ``Sy`` and ``Sz`` that commute with the
            generator (see :func:`~qalma.projections.invariants.conserved_charges`).
            Pass ``()`` to use no charges.
        parities : sequence of str, optional
            Parity-like symmetries (see
            :func:`~qalma.projections.invariants.invariant_operator_basis`).
            They are not detected.
        time_reversal : bool, default=False
            Whether the state is real (not detected).
        delta : float, default=1e-3
            Step of the finite differences of :meth:`expect`.
        tolerance, max_steps :
            Options of :func:`~qalma.tomography.maxent_tomography`.

        Returns
        -------
        TomographyResult
            The state, the multipliers and the diagnostics. ``state`` acts over
            the whole system (maximally mixed over the sites outside the
            block); :meth:`reduce` gives the state of the block.

        Raises
        ------
        NotImplementedError
            If the block has more than two sites.
        ValueError
            If a site is not in the system, or the block is empty.
        """
        block = self._block(sites)
        if not block:
            raise ValueError("the block has no sites.")
        if len(block) > MAXIMUM_REDUCED_SITES:
            raise NotImplementedError(
                _TOO_MANY_SITES.format(maximum=MAXIMUM_REDUCED_SITES, count=len(block))
            )
        if charges is None:
            charges = conserved_charges(self.k)
        basis = invariant_operator_basis(
            self.system,
            block,
            charges=charges,
            parities=parities,
            time_reversal=time_reversal,
        )
        if not basis:
            # Every operator of the block is broken by the symmetry: the
            # state is the maximally mixed one.
            generator = ScalarOperator(0.0, self.system)
            dimension = int(np.prod([self.system.dimensions[site] for site in block]))
            return TomographyResult(
                state=GibbsDensityOperator(generator, system=self.system),
                generator=generator,
                multipliers=np.zeros(0),
                values=np.zeros(0),
                reproduced=np.zeros(0),
                residual=0.0,
                steps=0,
                converged=True,
                log_partition=float(np.log(dimension)),
                rank=0,
                sites=block,
            )
        averages = np.asarray(self.expect(basis, delta=delta), dtype=complex)
        values = [float(value) for value in np.real(averages) / self.prefactor]
        return maxent_tomography(
            basis,
            values,
            self.system,
            sites=block,
            tolerance=tolerance,
            max_steps=max_steps,
        )

    def reduce(self, sites, state=None, **kwargs):
        r"""Return the reduced state of one or two sites.

        The SPA does not build the density matrix of a subsystem. It gives the
        expectation values of the operators of one and two sites, and the
        reduced state is reconstructed from them with the Max-Ent principle
        (see :meth:`tomography`, which accepts the options and gives the
        diagnostics of the reconstruction). It is a positive, normalized state
        that reproduces the expectation values of the invariant operators of
        the block, with the precision of :meth:`expect`.

        Parameters
        ----------
        sites : iterable of str or SystemDescriptor
            The sites to keep, one or two.
        state : optional
            Ignored. Included for interface compatibility.
        **kwargs
            Options of :meth:`tomography` (``charges``, ``parities``,
            ``time_reversal``, ``delta``, ``tolerance``, ``max_steps``).

        Returns
        -------
        GibbsDensityOperator
            The reduced state, with the system restricted to ``sites``.

        Raises
        ------
        NotImplementedError
            If more than two sites are asked.
        """
        del state
        block = self._block(sites)
        if not block:
            return ScalarOperator(self.prefactor, self.system)
        result = self.tomography(block, **kwargs)
        subsystem = self.system.subsystem(frozenset(block))
        return GibbsDensityOperator(
            result.generator, system=subsystem, prefactor=self.prefactor
        )

    def partial_trace(self, sites, max_exact_sites: Optional[int] = None):
        """Alias of :meth:`reduce`; ``max_exact_sites`` is ignored."""
        del max_exact_sites
        return self.reduce(sites)

    def to_qutip(self, block: Optional[Tuple[str, ...]] = None):
        """Not available: the SPA does not give the density matrix of the system."""
        raise NotImplementedError(_NO_DENSE_STATE)
