# Granular column collapse — Drucker–Prager

A column of cohesionless sand (width L0 = 0.1 m, height H0 = a L0) collapses under gravity on a rough floor.
The material uses `build_p2g_drucker_prager` (Klar et al. 2016 return mapping, φ = 30°, E = 0.35 MPa, ν = 0.3, ρ = 1600 kg/m³) with the APIC G2P and the Coulomb floor of `build_grid_op` (μ = tan φ).

```bash
python run_column_collapse.py                      # a = 0.5, 1, 2, 3
python run_column_collapse.py --aspect 2 --n-grid 400
```

The runout is compared with the experiments of Lube et al., Phys. Rev. E 72, 041301 (2005): (L − L0)/L0 = 1.2 a for a < 1.8 and 1.9 a^(2/3) for a > 2.8.
The front is the furthest point where the deposit is thicker than 5 % of H0; a one-cell thick layer of particles slides further and is ignored.

| a | (L − L0)/L0 | Lube et al. 2005 |
|---|---|---|
| 0.5 | 0.55 | 0.60 |
| 1 | 1.35 | 1.20 |
| 2 | 2.85 | 2.40 – 3.02 |
| 3 | 3.60 | 3.95 |

![deposits](../../docs/column_collapse.png)

`tests/test_drucker_prager.py` checks the return mapping (rest, rotation, elastic compression, tension, projection onto the cone) and compares `jax.grad` of the runout with respect to the friction angle with a central difference.
