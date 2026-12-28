r"""Static path approximation (SPA) and SPA+RPA (CSPA).

The Hamiltonian :math:`H=c+\sum_ih^0_i-\frac12\sum_{ab}V_{ab}O_aO_b` (see
:class:`~qalma.spa.lattice.SPALattice`) has an interaction that, once
:math:`V=\sum_\nu v_\nu u_\nu u_\nu^T` is diagonalized, is a sum of squares of
the collective operators :math:`Q_\nu=\sum_a u_{a\nu}O_a`,
:math:`-\tfrac12\sum_\nu v_\nu Q_\nu^2`. The Hubbard-Stratonovich
transformation writes :math:`Z` as a path integral over fields
:math:`x_\nu(\tau)` (see :cite:t:`Canosa2010SPA` and :cite:t:`MateraThesis`).
In the *static path approximation* only the static component :math:`x_\nu`
(the time average of the path) is integrated,

.. math::

    Z_\mathrm{SPA} = e^{-\beta c}\int\prod_\nu\sqrt{\frac{\beta}{2\pi v_\nu}}\,
    dx_\nu\; e^{-\beta\sum_\nu x_\nu^2/2v_\nu}\;
    \prod_i\mathrm{tr}\,e^{-\beta h_i(x)},
    \qquad h_i(x)=h^0_i-\sum_\nu x_\nu Q_{\nu,i}:

each site feels its own field, the projection of the static fields on its
operators. In the SPA+RPA (CSPA) the fluctuations of the non-static
components are included in the random-phase approximation for each :math:`x`,
which multiplies the integrand by

.. math::

    C_\mathrm{RPA}(x)=\prod_{\alpha>0}
    \frac{\omega_\alpha \sinh(\beta\lambda_\alpha/2)}
         {\lambda_\alpha \sinh(\beta\omega_\alpha/2)} .

Here :math:`\alpha=(i,k,l)` are the transitions
:math:`\lambda_\alpha=\varepsilon_k-\varepsilon_l` of the local Hamiltonians
:math:`h_i(x)`, and :math:`\pm\omega_\alpha` the eigenvalues of

.. math::

    A_{\alpha\alpha'}=\lambda_\alpha\delta_{\alpha\alpha'}
    + p_\alpha\sum_{ab}(O_a)_{-\alpha}\,V_{ab}\,(O_b)_{\alpha'},

with :math:`p_\alpha=p_k-p_l` the difference of the populations of the levels
of the transition and :math:`(O_a)_\alpha=\langle k|O_a|l\rangle`. For
identical sites with the same coupling between all of them and spin 1/2 these
expressions are Eqs. (5.17)-(5.22) of :cite:t:`MateraThesis`.

The RPA factor is real while the :math:`\omega_\alpha` are real or purely
imaginary with :math:`\beta|\omega_\alpha|<2\pi`, that is, until
:math:`\omega_\alpha^2+\omega_1^2` vanishes for the first Matsubara frequency
:math:`\omega_1=2\pi/\beta`. Beyond that point the CSPA breaks down: the
functions of this package warn (:class:`~qalma.spa.results.SPABreakdownWarning`) and use the
saddle point of the static integral (the mean field plus the RPA, as in
:cite:t:`Canosa2010SPA`).

Only the modes with :math:`v_\nu>0` (attractive) are integrated over a static
field. Up to three fields are integrated on a grid; if there are more
attractive modes, or to reduce the cost, ``numfields`` integrates the modes of
largest weight and leaves the static fields of the others at the saddle point
of the integral for each value of the integrated ones (the mean field of the
rest, with its Gaussian fluctuations :math:`\det(1-\beta V\chi)^{-1/2}`). With
more than three fields the integral is sampled with a Metropolis algorithm
(:meth:`~qalma.spa.lattice.SPALattice.sample`), and the averages are the mean over the samples of
the derivative of :math:`\ln W(x)` with respect to a parameter at fixed
:math:`x` (:meth:`~qalma.spa.lattice.SPALattice.sampled_expectation`,
:meth:`~qalma.spa.lattice.SPALattice.sampled_energy`).

The repulsive modes (:math:`v_\nu<0`) are never integrated: they are at the
saddle point, as the non-integrated attractive modes. With
:math:`x_\nu=v_\nu\langle Q_\nu\rangle` the mean field is the repulsive Hartree
term, the Gaussian factor of the fluctuations around it is
:math:`\det(1+\beta|V|\chi)^{-1/2}\le1` (always stable), and the RPA includes
them with their sign.

When the attractive modes that are not integrated order at a temperature
above the one of the calculation, their saddle point jumps between branches
and the integral does not converge with the grid: a warning asks for more
integrated fields.
"""

from qalma.spa.lattice import SPALattice
from qalma.spa.results import SPABreakdownWarning, SPAResult, SPASamples
from qalma.spa.state import SPAGibbsDensityOperator

__all__ = [
    "SPABreakdownWarning",
    "SPAGibbsDensityOperator",
    "SPALattice",
    "SPAResult",
    "SPASamples",
]
