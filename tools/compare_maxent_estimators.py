"""Compare error estimators of the adaptive Max-Ent evolution against the exact dynamics.

For each output time t the script records

  True errors (exact evolution with dense matrices):
    * rel_entropy     S(rho(t) || sigma~(t)),   sigma~ = exp(-K~)/Tr exp(-K~)
    * dK_cov_exact    ||K(t) - K~(t)||_cov,rho(t)   (centered: fluctuation norm)
    * dK_cov_ref      ||K(t) - K~(t)||_cov,sigma0   (same, in the geometry used)
    * obs_err         max_{i,a} |<S^a_i>_rho - <S^a_i>_sigma~|

  Estimators:
    * est_galerkin    QALMA's stats["errors"] (Delta t sum_a e_a |phi_a|, plus accumulated)
    * est_integral    int_{t_ref}^t ||pi_perp [H, K~(t')]||_cov,sigma0 dt'
                      = int sqrt(phi^T E phi) dt', E the Gram matrix of the residuals
                      pi_perp[H, Q_a]; accumulated over segments. Same Galerkin
                      argument, without the triangle inequality.
    * away            stats["away_from_ref"] = ||K~ - k_ref||_cov,sigma0

  Proposed drift measures of the reference state sigma0:
    * drift1_max/sum  one self-consistent step  kappa' = pi^(1)_{sigma0} K~(t):
                      max_i / sum_i S(sigma'_i || sigma0_i)
    * driftmf_max/sum same with the converged self-consistent MF of K~(t)

Usage:
    python compare_maxent_estimators.py --model heis_field --L 6 --order 4 --nbody 2 --tol 1e3

With a large --tol the basis is never rebuilt by the error budget, which
isolates the estimator. Use a realistic --tol to see when the adaptive scheme
updates the reference.
"""

import argparse
import json
import time

import numpy as np
import qutip
from scipy.linalg import eigh, expm

from qalma import build_system
from qalma.evolution import adaptive_projected_evolution
from qalma.meanfield import variational_quadratic_mfa
from qalma.operators.states import GibbsProductDensityOperator
from qalma.projections import n_body_projection

# ─────────────────────────────── models ──────────────────────────────────────


def setup(model, L):
    """Return system, Hamiltonian, initial generator K0 and local observables."""
    system = build_system("open chain lattice", "spin", L=L, J=1.0)
    sites = tuple(system.sites)
    sx = [system.site_operator(f"Sx@{s}") for s in sites]
    sy = [system.site_operator(f"Sy@{s}") for s in sites]
    sz = [system.site_operator(f"Sz@{s}") for s in sites]
    heis = system.global_operator("Hamiltonian")  # isotropic Heisenberg
    sz_tot = system.global_operator("Sz")
    xx = sum(sx[i] * sx[i + 1] + sy[i] * sy[i + 1] for i in range(L - 1))

    mid = L // 2 - 1
    if model == "xx_local":
        # Free-fermion test of Perez & Matera: local polarization in an XX chain.
        ham = xx.simplify()
        k0 = 1.0 * sz[mid]
    elif model == "heis_field":
        # Example notebook: Heisenberg chain in a field, local Sx perturbation.
        ham = (heis + sz_tot).simplify()
        k0 = 0.5 * sx[1]
    elif model == "precession_xxz":
        # Global precession: uniformly x-polarized state in an XXZ chain with
        # a field along z. The mean-field reference rotates on every site, so
        # global (summed) drift measures grow with L.
        zz = sum(sz[i] * sz[i + 1] for i in range(L - 1))
        ham = (xx + 0.5 * zz + 1.0 * sz_tot).simplify()
        k0 = (0.5 * sum(sx)).simplify()
    elif model == "quench_thermal":
        # Two-body initial generator: thermal state of an XX chain in a
        # transverse field, evolved with the Heisenberg Hamiltonian.
        ham = heis.simplify()
        k0 = (0.5 * (xx - 0.5 * sum(sx))).simplify()
    else:
        raise ValueError(model)
    obs = {
        f"{a}{i}": op
        for a, ops in (("x", sx), ("y", sy), ("z", sz))
        for i, op in enumerate(ops)
    }
    return system, sites, ham, k0, obs


# ─────────────────────────── dense helpers ───────────────────────────────────


def dense(op, sites):
    return op.to_qutip(sites).full()


def log_gibbs(kmat):
    """Return log(exp(-K)/Tr exp(-K)) and the state, by diagonalization."""
    w, v = eigh(kmat)
    w = w - w.min()
    logz = np.log(np.sum(np.exp(-w)))
    logrho = v @ np.diag(-w - logz) @ v.conj().T
    rho = v @ np.diag(np.exp(-w - logz)) @ v.conj().T
    return logrho, rho


def cov_fluct_norm(a, rho):
    """sqrt(<A^2> - <A>^2) for Hermitian A: cov norm of the centered operator."""
    m = np.real(np.trace(rho @ a))
    m2 = np.real(np.trace(rho @ a @ a))
    return np.sqrt(max(m2 - m * m, 0.0))


def local_factor(prod_state, site, d=2):
    fac = prod_state.site_factors_qutip
    return fac[site] if site in fac else qutip.qeye(d) / d


def site_rel_entropies(sig_a, sig_b, sites):
    return np.array(
        [
            qutip.entropy_relative(local_factor(sig_a, s), local_factor(sig_b, s))
            for s in sites
        ]
    )


def residual_gram(basis, phi_0):
    """Gram matrix E_ab = (pi_perp [H,Q_a], pi_perp [H,Q_b]) in the basis geometry."""
    from qalma.operators.functions import commutator

    sp = basis.sp
    ops = list(basis.operator_basis)
    comms = [commutator(q, basis.generator).simplify() for q in ops]
    n = len(ops)
    c = np.array(
        [[np.real(sp(comms[a], comms[b])) for b in range(n)] for a in range(n)]
    )
    h = np.array([[np.real(sp(ops[a], comms[b])) for b in range(n)] for a in range(n)])
    e = c - h.T @ basis.gram_inv @ h
    e = 0.5 * (e + e.T)
    return np.array(basis.gen_matrix, dtype=float), np.array(phi_0), e


def integral_estimate(segments, t, n_quad=60):
    """Accumulated int ||pi_perp[H,K~]|| dt' over the segments up to time t."""
    total = 0.0
    ends = [seg[0] for seg in segments[1:]] + [np.inf]
    for (t_ref, gen, phi0, e), t_end in zip(segments, ends):
        if t_ref > t:
            break
        upper = min(t, t_end)
        if upper <= t_ref:
            continue
        taus = np.linspace(0, upper - t_ref, n_quad)
        vals = []
        for tau in taus:
            phi = expm(tau * gen) @ phi0
            vals.append(np.sqrt(max(phi @ e @ phi, 0.0)))
        total += np.trapezoid(vals, taus)
    return total


# ───────────────────────────────── main ──────────────────────────────────────


def run(model, L, order, nbody, tol, tmax, nt, update_basis="update_basis"):
    from qalma.evolution import maxent_evol

    system, sites, ham, k0, obs = setup(model, L)
    ts = np.linspace(0, tmax, nt)

    # References active along the evolution: list of (t_ref, sigma0, k_ref)
    refs = []
    segments = []  # (t_ref, gen_matrix, phi_0, E)

    def on_update(parms):
        refs.append(
            (
                parms["t_ref"],
                (
                    parms["sigma_ref"].to_product_state()
                    if hasattr(parms["sigma_ref"], "to_product_state")
                    else parms["sigma_ref"]
                ),
                parms["k_ref"],
            )
        )
        segments.append(
            (parms["t_ref"],) + residual_gram(parms["basis"], parms["phi_0"])
        )

    t_start = time.time()
    sim = adaptive_projected_evolution(
        ham,
        k0,
        ts,
        order=order,
        n_body=nbody,
        tol=tol,
        e_ops=obs,
        store_states=True,
        on_update_basis_callback=on_update,
        basis_update_callback=getattr(maxent_evol, update_basis),
    )
    wall = time.time() - t_start

    # Exact evolution
    hmat = dense(ham, sites)
    k0mat = dense(k0, sites)
    obs_mats = {key: dense(op, sites) for key, op in obs.items()}

    # Several updates can happen at the same t_ref (retries); keep the last.
    effective_segments = []
    for seg in segments:
        if effective_segments and abs(effective_segments[-1][0] - seg[0]) < 1e-12:
            effective_segments[-1] = seg
        else:
            effective_segments.append(seg)

    rows = []
    for idx, t in enumerate(sim.time_span):
        t = float(t)
        u = expm(-1j * t * hmat)
        k_ex = u @ k0mat @ u.conj().T
        logrho, rho = log_gibbs(k_ex)
        k_ap = sim.states[idx]
        k_apmat = dense(k_ap, sites)
        logsig, sig = log_gibbs(k_apmat)

        # active reference: last update with t_ref <= t
        t_ref, sigma0, _ = [r for r in refs if r[0] <= t + 1e-12][-1]
        sigma0_mat = sigma0.to_qutip(sites).full()

        dk = k_ex - k_apmat
        rel_s = np.real(np.trace(rho @ (logrho - logsig)))
        obs_err = max(
            abs(np.real(np.trace(rho @ m)) - np.real(np.trace(sig @ m)))
            for m in obs_mats.values()
        )

        # drift of the reference: one SC step and converged SC MF
        kappa1 = n_body_projection(k_ap, n_max=1, sigma=sigma0).hermitian_part()
        sig1 = GibbsProductDensityOperator(kappa1).to_product_state()
        d1 = site_rel_entropies(sig1, sigma0, sites)
        sig_mf = variational_quadratic_mfa(
            k_ap, numfields=0, sigma_ref=sigma0, max_self_consistent_steps=50
        )
        dmf = site_rel_entropies(sig_mf, sigma0, sites)

        rows.append(
            dict(
                t=t,
                t_ref=float(t_ref),
                rel_entropy=float(rel_s),
                dK_cov_exact=float(cov_fluct_norm(dk, rho)),
                dK_cov_ref=float(cov_fluct_norm(dk, sigma0_mat)),
                obs_err=float(obs_err),
                est_galerkin=float(sim.stats["errors"][idx]),
                est_integral=float(integral_estimate(effective_segments, t)),
                away=float(np.real(sim.stats["away_from_ref"][idx])),
                drift1_max=float(d1.max()),
                drift1_sum=float(d1.sum()),
                driftmf_max=float(dmf.max()),
                driftmf_sum=float(dmf.sum()),
            )
        )

    return dict(
        model=model,
        L=L,
        order=order,
        nbody=nbody,
        tol=tol,
        tmax=tmax,
        update_basis=update_basis,
        wall_time=wall,
        updates=[float(r[0]) for r in refs],
        rows=rows,
        t_reached=float(sim.time_span[-1]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        default="heis_field",
        choices=["xx_local", "heis_field", "quench_thermal", "precession_xxz"],
    )
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--nbody", type=int, default=2)
    ap.add_argument("--tol", type=float, default=1e3)
    ap.add_argument("--tmax", type=float, default=4.0)
    ap.add_argument("--nt", type=int, default=21)
    ap.add_argument(
        "--update-basis",
        default="update_basis",
        choices=["update_basis", "update_basis_light", "update_basis_heavy"],
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = run(
        args.model,
        args.L,
        args.order,
        args.nbody,
        args.tol,
        args.tmax,
        args.nt,
        args.update_basis,
    )
    out = args.out or (
        f"est_{args.model}_L{args.L}_o{args.order}_n{args.nbody}"
        f"_tol{args.tol:g}.json"
    )
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(
        f"{out}: reached t={res['t_reached']}, updates at {res['updates']}, "
        f"{res['wall_time']:.1f}s"
    )


if __name__ == "__main__":
    main()
