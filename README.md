# *JAX-MPM*: Differentiable Material Point Method in JAX

[![arXiv](https://img.shields.io/badge/arXiv-2507.04192-b31b1b.svg)](https://arxiv.org/abs/2507.04192)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![JAX](https://img.shields.io/badge/JAX-%E2%89%A50.4.20-blue.svg)](https://github.com/google/jax)

A general-purpose **differentiable meshfree solver** built on
[JAX](https://github.com/google/jax) and the
[Material Point Method (MPM)](https://en.wikipedia.org/wiki/Material_point_method),
enabling GPU-accelerated **forward and inverse modelling** of large
deformations, frictional contact, and inelastic materials — with emphasis on
geomechanics and geophysical hazard applications.

## Paper and resources

**Honghui Du and QiZhi He.** JAX-MPM: a learning-augmented differentiable meshfree framework for GPU-accelerated Lagrangian simulation and geophysical inverse modeling. *Engineering with Computers*, **42**, article 85 (2026).

[Journal article](https://doi.org/10.1007/s00366-026-02320-6) · [Published PDF](https://link.springer.com/content/pdf/10.1007/s00366-026-02320-6.pdf) · [Overview and results](https://honghui-du.github.io/publication/jax-mpm/) · [Preprint](https://arxiv.org/abs/2507.04192)

---

## Design Philosophy 🧠

- [x] **Fully differentiable** — gradients through the entire time-stepping
      pipeline via `jax.grad`, enabling gradient-based inverse modelling
- [x] **GPU-accelerated** — leverages JAX's XLA backend for high-throughput
      forward simulation
- [x] **Memory-efficient** — `jax.remat` + block-scan strategy keeps GPU memory
      bounded regardless of the number of time-steps
- [x] **Modular** — solver components (shape functions, transfers, BCs) are
      separate, composable building blocks
- [x] **Research-ready** — seamlessly couples with neural networks and deep
      learning models via JAX's ecosystem

---

## Installation ⚙️

For coding assistants, the optional [JAX-MPM skill](skills/jax-mpm/SKILL.md)
maps existing examples, parameter conventions, resource caveats, and the published
citation. It adds no simulation code and does not run jobs on installation.

```bash
git clone https://github.com/IntelligentMechanicsLab/JAX-MPM.git
cd JAX-MPM
pip install -r requirements.txt
```

> **Note:** For GPU support, install the appropriate
> [JAX GPU build](https://github.com/google/jax#installation) first.

---

## Repository Structure 📁

```
JAX-MPM/
├── jaxmpm/                         # Core solver library
│   ├── __init__.py
│   ├── config.py                   #   Simulation configuration (MPMConfig dataclass)
│   ├── particles.py                #   Particle initialisation utilities
│   ├── shape_functions.py          #   Quadratic B-spline weights (APIC / TPIC)
│   ├── shape_functions_wls.py      #   WLS boundary-corrected shape functions
│   ├── transfer.py                 #   P2G & G2P transfers — APIC
│   ├── transfer_tpic.py            #   G2P transfer — TPIC (Taylor PIC)
│   ├── transfer_flip.py            #   P2G & G2P transfers — FLIP/PIC blend
│   ├── transfer_wls.py             #   P2G & G2P transfers — WLS boundary correction
│   ├── transfer_dp.py              #   P2G transfer — Drucker–Prager granular media
│   ├── boundary.py                 #   Grid operations: Coulomb friction, frictionless
│   ├── solver.py                   #   Differentiable time-stepper (scan + remat)
│   └── solver_wls.py               #   Convenience wrapper: solver with WLS kernels
│
├── examples/                       # Reproducing paper results
│   ├── dam_break_friction_inversion/   §5.3 — spatially varying friction inversion
│   │   ├── README.md
│   │   ├── generate_data.py        #   Forward sim → ground-truth trajectory
│   │   ├── train.py                #   Gradient-based friction inversion (APIC kernel)
│   │   ├── train_wls.py            #   Same inversion with WLS-corrected kernel
│   │   └── plot_results.py         #   Visualisation
│   ├── dam_break_validation/           §4.1.1 — transfer scheme comparison
│   │   ├── README.md
│   │   └── run_validation.py       #   APIC / TPIC / FLIP vs Ritter analytical solution
│   └── granular_column_collapse/       Drucker–Prager sand column vs Lube et al. (2005)
│       ├── README.md
│       └── run_column_collapse.py
│
├── tests/                          # pytest
│
├── docs/                           # Figures used in this README
├── requirements.txt
├── LICENSE
└── README.md                       # ← you are here
```

---

## Quick Start 🚀

### Forward simulation

```python
from jaxmpm import MPMConfig, initialize_block_particles, build_solver
import jax.numpy as jnp

cfg = MPMConfig(domain_x=2.0, domain_y=0.4, n_grid_x=200,
                dt=3e-5, total_time=0.4)

x0, n_p = initialize_block_particles(cfg, block_x=0.5, block_y=0.3)
simulate  = build_solver(cfg, n_p)

# friction_bands: raw values for 4 trainable bands (5th fixed to 0)
friction_raw = jnp.array([0.0, 0.5, 0.1, 0.2])

F0 = jnp.tile(jnp.eye(2), (n_p, 1, 1))   # deformation gradient (identity)
F, v, x, C, x_hist = simulate(
    F0,                              # deformation gradient
    jnp.zeros((n_p, 2)),            # velocity
    x0,                              # position
    jnp.zeros((n_p, 2, 2)),         # APIC affine matrix
    friction_raw,                    # friction bands
)
```

### Inverse problem (gradient-based)

```python
import jax

@jax.jit
def loss_fn(friction_raw):
    _, _, _, _, x_hist = simulate(F0, v0, x0, C0, friction_raw)
    return jnp.sum(jnp.linalg.norm(x_hist - x_observed, axis=-1))

grads = jax.grad(loss_fn)(friction_raw)  # ← automatic differentiation!
```

See [`examples/dam_break_friction_inversion/`](examples/dam_break_friction_inversion/)
for a complete, runnable inverse-problem workflow.

---

## Results 📷

### Dam-break validation — APIC / TPIC / FLIP vs Ritter (§4.1.1)

<p align="center">
      <img src="docs/validation_comparison.png" width="900" alt="Dam-break validation: particle snapshots and wave-front comparison for APIC, TPIC and FLIP against the Ritter analytical solution" />
</p>

| APIC | TPIC | FLIP |
|:----:|:----:|:----:|
| ![APIC animation](examples/dam_break_validation/dam_break_apic.gif) | ![TPIC animation](examples/dam_break_validation/dam_break_tpic.gif) | ![FLIP animation](examples/dam_break_validation/dam_break_flip.gif) |

### Spatially varying friction inversion (§5.3)

<p align="center">
      <img src="docs/inversion_loss.png" width="600" alt="Training convergence: loss vs epoch for the friction inversion problem" />
</p>

<p align="center">
      <img src="docs/inversion_result.png" width="600" alt="Friction inversion result: recovered vs true bottom friction field and final particle state" />
</p>

---

## Examples 📖

| Example | Section | Description |
|---------|---------|-------------|
| [Dam-break validation](examples/dam_break_validation/) | §4.1.1 | Compare APIC / TPIC / FLIP against the Ritter analytical solution |
| [Dam-break friction inversion](examples/dam_break_friction_inversion/) | §5.3 | Recover spatially varying bottom friction from sparse Lagrangian observations |
| [Granular column collapse](examples/granular_column_collapse/) | — | Drucker–Prager sand column collapse vs the Lube et al. (2005) runout scaling |
*More examples will be added progressively.*

---

## Citation 🔥

If you use JAX-MPM or a version derived from it in published research, please cite Du and He (2026), Engineering with Computers, DOI: 10.1007/s00366-026-02320-6. If you release a fork or build another package using JAX-MPM code, please acknowledge JAX-MPM in your README and link to the original repository.

```bibtex
@article{du2026jax,
  title = {{JAX-MPM: a learning-augmented differentiable meshfree framework for GPU-accelerated Lagrangian simulation and geophysical inverse modeling}},
  author = {Du, Honghui and He, QiZhi},
  journal = {Engineering with Computers},
  volume = {42},
  pages = {85},
  year = {2026},
  doi = {10.1007/s00366-026-02320-6},
  url = {https://doi.org/10.1007/s00366-026-02320-6}
}
```

The [arXiv preprint](https://arxiv.org/abs/2507.04192) is also available. Section references in this README refer to the published article.

---

## Acknowledgement 👍

This work is developed by the
[Computational Intelligence and Multiphysics Simulation Lab](https://qzhe.umn.edu/) at the University of Minnesota.

---

## License

[MIT](LICENSE) © 2025 Honghui Du, QiZhi He
