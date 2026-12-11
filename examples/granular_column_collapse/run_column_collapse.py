"""2-D granular column collapse with the Drucker-Prager P2G.

Compares the deposit runout with the experimental scaling of Lube et al.,
Phys. Rev. E 72, 041301 (2005): (L - L0)/L0 = 1.2 a for a < 1.8 and
1.9 a^(2/3) for a > 2.8, with a = H0/L0.
"""

import argparse

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from jaxmpm import MPMConfig, build_g2p, build_grid_op, build_p2g_drucker_prager, build_shape_fn
from jaxmpm.particles import initialize_block_particles

p = argparse.ArgumentParser()
p.add_argument("--aspect", type=float, nargs="+", default=[0.5, 1.0, 2.0, 3.0])
p.add_argument("--friction-angle", type=float, default=30.0)
p.add_argument("--n-grid", type=int, default=200)
args = p.parse_args()

L0, phi = 0.1, args.friction_angle
fig, ax = plt.subplots(len(args.aspect), 1, figsize=(8, 2 * len(args.aspect)), squeeze=False)
for k, a in enumerate(args.aspect):
    cfg = MPMConfig(domain_x=1.0, domain_y=a * L0 + 0.05, n_grid_x=args.n_grid, dt=1e-4, total_time=1.2, rho0=1600.0)
    x, n_p = initialize_block_particles(cfg, L0, a * L0)
    shape, g2p, grid_op = build_shape_fn(cfg), build_g2p(cfg), build_grid_op(cfg)
    p2g = build_p2g_drucker_prager(cfg, E=3.5e5, nu=0.3, friction_angle=phi)
    fric = jnp.full((cfg.n_grid_x + 1, cfg.n_grid_y + 1), np.tan(np.deg2rad(phi)))

    def step(s, _):
        F, v, x, C = s
        base, fx, w = shape(x)
        F, gv, gm = p2g(F, v, x, C, base, fx, w)
        return (F, *g2p(grid_op(gv, gm, fric), v, x, base, fx, w)), None

    s = (jnp.tile(jnp.eye(2), (n_p, 1, 1)), jnp.zeros((n_p, 2)), x, jnp.zeros((n_p, 2, 2)))
    x = np.asarray(jax.jit(lambda s: jax.lax.scan(step, s, None, length=cfg.n_steps)[0][2])(s))

    # front = furthest point where the deposit is thicker than 5% of H0 (ignores the one-cell sliding tail)
    bins = np.arange(0, cfg.domain_x, cfg.dh)
    h = np.zeros(len(bins))
    np.maximum.at(h, np.minimum((x[:, 0] / cfg.dh).astype(int), len(bins) - 1), x[:, 1])
    runout = (bins[h > 0.05 * a * L0].max() + cfg.dh - L0) / L0
    ref = 1.2 * a if a < 1.8 else 1.9 * a ** (2 / 3) if a > 2.8 else (1.2 * a, 1.9 * a ** (2 / 3))
    print(f"a = {a}: {n_p} particles, (L - L0)/L0 = {runout:.2f}, Lube et al. 2005: {np.round(ref, 2)}")

    ax[k, 0].scatter(x[:, 0], x[:, 1], s=0.2)
    ax[k, 0].set(aspect="equal", xlim=(0, cfg.domain_x), title=f"a = {a}")
fig.tight_layout()
fig.savefig("column_collapse.png", dpi=150)
