import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmpm import MPMConfig, build_p2g_drucker_prager, build_g2p, build_grid_op, build_shape_fn
from jaxmpm.particles import initialize_block_particles

E, NU, PHI = 3.5e5, 0.3, 30.0
cfg = MPMConfig(domain_x=0.8, domain_y=0.3, n_grid_x=80, dt=2e-4, total_time=0.1, rho0=1600.0)
shape = build_shape_fn(cfg)


def project(F, phi=PHI):
    x = jnp.tile(jnp.array([0.4, 0.15]), (F.shape[0], 1))
    z = jnp.zeros_like(x)
    F, gv, _ = build_p2g_drucker_prager(cfg, E, NU, phi)(F, z, x, jnp.zeros_like(F), *shape(x))
    return F, gv


def hencky(F):
    lam, U = np.linalg.eigh(np.float64(F) @ np.float64(F).T)
    return U @ np.diag(0.5 * np.log(lam)) @ U.T


def rot(t):
    return jnp.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def test_rest_and_rotation():
    F = jnp.stack([jnp.eye(2), rot(0.3)])
    Fn, gv = project(F)
    np.testing.assert_allclose(Fn, F, atol=1e-6)
    np.testing.assert_allclose(gv, 0, atol=1e-6)


def test_elastic_compression_unchanged():
    F = (0.99 * rot(0.2) @ jnp.diag(jnp.array([1.0, 0.999])))[None]
    np.testing.assert_allclose(project(F)[0], F, atol=1e-6)


def test_tension_is_stress_free():
    F = (rot(0.4) @ jnp.diag(jnp.array([1.02, 0.995])))[None]
    Fn = np.asarray(project(F)[0][0])
    np.testing.assert_allclose(Fn @ Fn.T, np.eye(2), atol=1e-6)


@pytest.mark.parametrize("phi", [20.0, 30.0, 40.0])
def test_shear_returns_to_cone(phi):
    F = (rot(0.1) @ jnp.diag(jnp.array([1.05, 0.93])))[None]
    eps = hencky(np.asarray(project(F, phi)[0][0]))
    mu, lam = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))
    s = np.sin(np.deg2rad(phi))
    alpha = np.sqrt(2 / 3) * 2 * s / (3 - s)
    tr = np.trace(eps)
    dev = eps - tr / 2 * np.eye(2)
    assert tr < 0
    assert abs(np.linalg.norm(dev) + (lam + mu) / mu * tr * alpha) < 1e-6
    e0 = hencky(np.asarray(F[0]))
    d0 = e0 - np.trace(e0) / 2 * np.eye(2)
    np.testing.assert_allclose(dev / np.linalg.norm(dev), d0 / np.linalg.norm(d0), atol=1e-5)


def test_grad_finite_at_rest():
    g = jax.grad(lambda a: project(jnp.eye(2)[None] * a)[0].sum())(1.0)
    assert np.isfinite(g)


def test_grad_near_equal_stretches():
    W = jnp.asarray(np.random.default_rng(0).normal(size=(cfg.n_grid_x + 1, cfg.n_grid_y + 1, 2)), jnp.float32)
    X = jnp.array([[1.0, 0.3], [-0.2, 0.5]])

    def g(d):
        return jax.grad(lambda F: ((project(F[None])[1] * W).sum()))(0.99 * (jnp.eye(2) + d * X))

    for d in (1e-7, 1e-6, 1e-5):
        np.testing.assert_allclose(g(d), g(0.0), rtol=1e-4)


def test_friction_angle_gradient():
    x0, n_p = initialize_block_particles(cfg, 0.1, 0.2)
    g2p, grid_op = build_g2p(cfg), build_grid_op(cfg)
    fric = jnp.full((cfg.n_grid_x + 1, cfg.n_grid_y + 1), 0.5)

    def runout(phi):
        p2g = build_p2g_drucker_prager(cfg, E, NU, phi)

        def step(s, _):
            F, v, x, C = s
            base, fx, w = shape(x)
            F, gv, gm = p2g(F, v, x, C, base, fx, w)
            return (F, *g2p(grid_op(gv, gm, fric), v, x, base, fx, w)), None

        s = (jnp.tile(jnp.eye(2), (n_p, 1, 1)), jnp.zeros((n_p, 2)), x0, jnp.zeros((n_p, 2, 2)))
        return jax.lax.scan(step, s, None, length=cfg.n_steps)[0][2][:, 0].mean()

    g = jax.grad(runout)(PHI)
    fd = (runout(PHI + 0.5) - runout(PHI - 0.5)) / 1.0
    assert g < 0
    np.testing.assert_allclose(g, fd, rtol=0.05)
