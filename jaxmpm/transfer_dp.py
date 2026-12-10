"""
Particle-to-grid transfer for granular media (APIC, Drucker-Prager).

Elastoplasticity follows Klar et al., "Drucker-Prager elastoplasticity for
sand animation", ACM TOG 35(4), 2016: the elastic deformation gradient is
tracked per particle, its Hencky strain is projected back onto the
Drucker-Prager cone, and the material separates without cohesion in tension.
The strain is taken in closed form instead of by an SVD, so gradients stay
finite when the stretches are equal (e.g. at rest). G2P and the grid operator
are the APIC ones.
"""

import jax.numpy as jnp
from jax import jit


def build_p2g_drucker_prager(cfg, E, nu, friction_angle):
    """Return a JIT-compiled P2G for a cohesionless Drucker-Prager material.

    Parameters
    ----------
    cfg : MPMConfig
    E, nu : float
        Young's modulus and Poisson's ratio.
    friction_angle : float
        Internal friction angle in degrees.

    The returned ``p2g(F, v, x, C, base, fx, w)`` has the signature of
    :func:`jaxmpm.transfer.build_p2g`; ``F`` is the elastic deformation
    gradient.
    """
    dt, dh, inv_dh = cfg.dt, cfg.dh, cfg.inv_dh
    p_mass, p_vol0 = cfg.p_mass, cfg.p_vol0
    nx, ny = cfg.n_grid_x, cfg.n_grid_y
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    s = jnp.sin(jnp.deg2rad(friction_angle))
    alpha = jnp.sqrt(2 / 3) * 2 * s / (3 - s)

    eye = jnp.eye(2)

    def safe_sqrt(q):
        # sqrt with a finite gradient at 0 (repeated eigenvalues, zero deviator)
        ok = q > 1e-20
        return jnp.where(ok, jnp.sqrt(jnp.where(ok, q, 1.0)), 0.0)

    def even(q, exact, c1):
        # exact(sqrt(q)), Taylor 1 + c1 q for tiny q so the gradient stays finite and float32 exact
        small = q < 1e-6
        return jnp.where(small, 1 + c1 * q, exact(jnp.sqrt(jnp.where(small, 1.0, q))))

    def sym_fun(A, mean, slope):
        # f(A) = mean I + slope (A - m I) for symmetric 2x2 A with eigenvalues m +- sqrt(q)
        m = 0.5 * (A[:, 0, 0] + A[:, 1, 1])
        q = (0.5 * (A[:, 0, 0] - A[:, 1, 1])) ** 2 + A[:, 0, 1] ** 2
        return mean(m, q)[:, None, None] * eye + slope(m, q)[:, None, None] * (A - m[:, None, None] * eye)

    # mean and divided difference of log and exp in closed form, no cancellation between f(m + r) and f(m - r)
    log = (lambda m, q: 0.5 * jnp.log(m**2 - q), lambda m, q: even(q / m**2, lambda t: jnp.arctanh(t) / t, 1 / 3) / m)
    exp = (lambda m, q: jnp.exp(m) * even(q, jnp.cosh, 1 / 2), lambda m, q: jnp.exp(m) * even(q, lambda r: jnp.sinh(r) / r, 1 / 6))

    def project(F):
        eps = 0.5 * sym_fun(F @ jnp.swapaxes(F, -1, -2), *log)  # Hencky strain
        tr = jnp.trace(eps, axis1=1, axis2=2)[:, None, None]
        dev = eps - tr / 2 * eye
        ndev = safe_sqrt((dev**2).sum((1, 2)))[:, None, None]
        dgamma = ndev + (2 * lam + 2 * mu) / (2 * mu) * tr * alpha
        eps_new = jnp.where(
            tr >= 0, 0.0, jnp.where(dgamma > 0, eps - dgamma * dev / jnp.where(ndev > 0, ndev, 1.0), eps)
        )
        F = sym_fun(eps_new, *exp) @ sym_fun(-eps, *exp) @ F
        tau = 2 * mu * eps_new + lam * jnp.trace(eps_new, axis1=1, axis2=2)[:, None, None] * eye
        return F, tau

    @jit
    def p2g(F, v, x, C, base, fx, w):
        F, tau = project((jnp.eye(2) + dt * C) @ F)
        affine = (-dt * 4.0 * p_vol0 * inv_dh**2) * tau + p_mass * C
        grid_v = jnp.zeros((nx + 1, ny + 1, 2))
        grid_m = jnp.zeros((nx + 1, ny + 1))
        for i in range(3):
            for j in range(3):
                dpos = (jnp.array([i, j], dtype=float) - fx) * dh
                weight = w[i, :, 0] * w[j, :, 1]
                idx = base + jnp.array([i, j])
                contrib = weight[:, None] * (p_mass * v + jnp.einsum("pij,pj->pi", affine, dpos))
                grid_v = grid_v.at[idx[:, 0], idx[:, 1]].add(contrib)
                grid_m = grid_m.at[idx[:, 0], idx[:, 1]].add(weight * p_mass)
        return F, grid_v, grid_m

    return p2g
