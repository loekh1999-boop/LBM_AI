# LBM_AI

Minimal, pure-NumPy 2D lattice Boltzmann (LBM) framework: D2Q9 lattice, BGK
collision operator, and periodic / no-slip / free-slip boundary conditions as
reusable building blocks. Structured so it can be extended later (other
collision operators, lattices, obstacles, more dimensions) without rewriting.

## Physics conventions

- D2Q9 lattice: 9 velocities `c` (rest, 4 cardinals, 4 diagonals), weights
  `w = [4/9, 1/9 x4, 1/36 x4]`, lattice sound speed `c_s^2 = 1/3`.
- Lattice units: `dx = dt = 1`.
- Collision: BGK, `f <- f - (f - f_eq)/tau`, kinematic viscosity
  `nu = (tau - 0.5)/3`.
- Equilibrium: `f_eq_i = w_i rho (1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u^2)`.
- Populations `f` are stored with shape `(9, ny, nx)`.

## Layout

- `lbm.py` — D2Q9 constants (`c`, `w`, `opp`), `equilibrium()`, `bgk_collide()`,
  `stream()` (via `np.roll`), `macros()` -> `rho, u`.
- `boundaries.py` — boundary conditions on boolean solid masks:
  - `apply_periodic(f)` — wrap-around (already implied by `np.roll` streaming;
    kept as an explicit hook, e.g. for the x-axis),
  - `apply_no_slip(f, mask)` — halfway bounce-back, `f_i <- f_opp(i)`,
  - `apply_free_slip(f, mask)` — specular reflection (normal velocity component
    reverses, tangential preserved); on y-normal (top/bottom) walls swaps
    2<->4, 5<->8, 6<->7, on x-normal (left/right) walls swaps 1<->3, 5<->6,
    7<->8. The wall normal is inferred from the mask.
- `simulation.py` — `Simulation(nx, ny, tau)` holding `f`, `f_post`;
  `step()` = collide -> apply boundaries -> stream; `run(n_steps)`; `stats()`.
- `main.py` — demo (see below).

## Run

```
pip install -r requirements.txt
python main.py
```

## Demo

`main.py` runs channel Poiseuille flow: `nx=64`, `ny=32`, `tau=0.8`, periodic in
x, no-slip at the top/bottom walls (boolean mask rows), constant body force
`F_x = 1e-5` per node added to the equilibrium velocity as
`u_eq = u + tau*F/rho`, for `N = 5000` steps from `rho0 = 1` at rest. It prints
total mass at start vs end, max |u|, mean u_x, and the centerline u_x profile,
showing mass conservation and a parabolic profile with max at the centerline.

To run the demo with free-slip top/bottom walls instead, change in `main.py`:

```python
from boundaries import apply_free_slip
sim.boundary = apply_free_slip
```
