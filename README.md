# LBM_AI

Minimal, pure-NumPy 2D lattice Boltzmann (LBM) framework: D2Q9 lattice, BGK
collision operator, and no-slip / free-slip boundary conditions as
reusable building blocks. Structured so it can be extended later (other
collision operators, lattices, obstacles, more dimensions) without rewriting.

## Physics conventions

- D2Q9 lattice: 9 velocities `c` (rest, 4 cardinals, 4 diagonals), weights
  `w = [4/9, 1/9 x4, 1/36 x4]`, lattice sound speed `c_s^2 = 1/3`.
- Lattice units: `dx = dt = 1`.
- Collision: BGK, `f <- f - (f - f_eq)/tau`, kinematic viscosity
  `nu = (tau - 0.5)/3` (requires `tau > 0.5`).
- Equilibrium: `f_eq_i = w_i rho (1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u^2)`.
- Populations `f` are stored with shape `(9, ny, nx)`.

### Forcing scheme

A constant body force `F` is applied through the shifted equilibrium velocity
`u_eq = u + tau*F/rho` inside `collision_operator_BGK(f, tau, force=F)`. This
scheme is **first-order accurate in F** and applies the force at every node,
solid nodes included; the demo stays in the low-Mach regime so the error is
small. Each step adds momentum `F` per node, giving the expected parabolic
Poiseuille profile in a steady channel.

### Wall-location convention

No-slip uses half-way bounce-back on the solid rows, so the effective wall
planes sit half a lattice spacing outside the solid nodes: at `y = -0.5` and
`y = ny - 0.5`. The effective channel height is therefore `H = ny`, and the
analytic centerline velocity is `u_max = F H^2 / (8 nu)`.

## Layout

- `lbm.py` — D2Q9 constants (`c`, `w`, `opp`), `equilibrium()`,
  `collision_operator_BGK()` (the single collision path, with optional
  forcing), `streaming_operator()` (via `np.roll`),
  `macroscopic_observables()` -> `rho, u`.
- `boundaries.py` — boundary conditions on boolean solid masks:
  - `BCs_no_slip(f, mask)` — half-way bounce-back, `f_i <- f_opp(i)`,
  - `BCs_free_slip(f, mask)` — specular reflection (normal velocity component
    reverses, tangential preserved); on y-normal (top/bottom) walls swaps
    2<->4, 5<->8, 6<->7, on x-normal (left/right) walls swaps 1<->3, 5<->6,
    7<->8. The mask must be axis-aligned; the wall normal is inferred from it
    and a non-axis-aligned mask raises `ValueError`.
  - Periodic wrap-around in the streaming direction is already implied by
    `np.roll` and needs no explicit hook.
- `simulation.py` — `Simulation(nx, ny, tau, rho=1.0, force=None)` holding
  `f`; `step()` = collide -> apply boundaries -> stream; `run(n_steps)`;
  `flow_observables()`; `nu` property with `nu = (tau - 0.5)/3`. The
  constructor validates positive grid sizes, `tau > 0.5`, `rho > 0`, and the
  force shape `(2, ny, nx)`, and initializes `f = equilibrium(rho, 0)`.
- `main.py` — demo entry point (see below); `--plot` additionally saves PNGs.
- `tests/test_lbm.py` — pytest suite (mass conservation for several `rho`,
  no-slip bounce-back, free-slip specular reflection, invalid-mask
  `ValueError`), run in CI by `.github/workflows/tests.yml`.

## Run

```
pip install -r requirements.txt
python main.py
```

## Tests

```
pip install pytest
python -m pytest -q
```

The suite covers particle (mass) conservation over many steps (for `rho = 1.0`
and `rho = 1.2`) and the boundary conditions: no-slip bounce-back and free-slip
specular reflection on a wall mask, plus the invalid-mask `ValueError` check.

CI runs the suite on Python 3.11/3.12/3.13 with a pinned NumPy.

## Plots

`python main.py --plot` additionally saves three figures and is the only part
that needs matplotlib — an optional dependency, not part of the runtime
dependencies (`requirements.txt` stays NumPy-only):

```
pip install matplotlib
python main.py --plot
```

It reruns the demo and saves `flow_contour.png` (velocity magnitude over the
full domain), `density_contour.png` (rho), and `velocity_profile.png`
(centerline u_x line plot).

## Demo

`main.py` runs channel Poiseuille flow: `nx=64`, `ny=32`, `tau=0.8`, `rho=1.0`
(named constant `RHO`), periodic in x, no-slip at the top/bottom walls
(boolean mask rows), constant body force `F_x = 1e-5` per node, for
`N = 5000` steps from rest. It prints total mass at start vs end, the
viscosity, max |u|, mean u_x, and the centerline u_x profile, showing mass
conservation and a parabolic profile with max at the centerline.
Expected output (head):

```
total mass start : 2048.0000000000
total mass end   : 2047.9999999993
mass drift       : -6.667e-10
viscosity nu     : 0.100000 (from tau = 0.8)
max |u|          : 0.011778
mean u_x         : 0.007568
centerline u_x   : 0.011778 (at y = 15)
```

With `H = ny = 32` and `nu = 0.1` the analytic value is `u_max = F H^2/(8 nu) =
0.0128`; the measured `0.0118` sits ~8% below it, consistent with the
first-order forcing scheme and the finite 5000-step run.

To run the demo with free-slip top/bottom walls instead, change in `main.py`:

```python
from boundaries import BCs_free_slip
sim.boundary = BCs_free_slip
```

## Kelvin-Helmholtz demo

`kelvin_helmholtz.py` runs a 2D Kelvin-Helmholtz instability in a fully periodic
box (no walls, no body force): two counter-flowing streams
`u_x(y) = u0 tanh((y - ny/2)/delta)` plus a small seed perturbation
`u_y(x) = amplitude sin(2 pi x / nx)`, with `nx=ny=128`, `tau=0.6`, `u0=0.05`,
for 10000 steps. It prints total mass (conserved), kinetic energy, enstrophy,
max |u| (stays < 0.1) and max |u_y| (grows as the instability rolls up).

```
python kelvin_helmholtz.py
python kelvin_helmholtz.py --plot   # also saves kh_vorticity_{start,mid,end}.png and kh_energy.png
```

## License

MIT (see `LICENSE`).
