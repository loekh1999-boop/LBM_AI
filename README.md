# LBM_AI

Minimal, pure-NumPy 2D lattice Boltzmann (LBM) framework: D2Q9 lattice, BGK
collision operator, and no-slip / free-slip boundary conditions as
reusable building blocks, plus a small case-based runner so every scenario
is one interchangeable module driven by a single CLI.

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

```
LBM_AI/
├── run.py                     # thin wrapper: from lbm_ai.cli import main; main()
├── pyproject.toml             # lbm-ai package, python >=3.10, dep numpy, extra "plot", script lbm-run
├── conftest.py                # makes the repo root importable for pytest
├── lbm_ai/
│   ├── __init__.py            # re-exports Simulation, lbm/boundary helpers, __version__
│   ├── lbm.py                 # D2Q9 constants (c, w, opp) + equilibrium, collision, streaming, observables
│   ├── boundaries.py          # BCs_no_slip / BCs_free_slip on boolean masks, BCs_check_mask
│   ├── simulation.py          # Simulation: step() = collide -> boundaries -> stream
│   ├── runner.py              # THE one main loop: run_case() + history + snapshots + output writing
│   ├── plotting.py            # generic plot helpers, lazy matplotlib (Agg)
│   ├── cli.py                 # argparse + --set overrides + CASES registry dispatch
│   └── cases/
│       ├── __init__.py        # CASES registry dict
│       ├── base.py            # CaseConfig base dataclass (steps, log_every, outdir, plot)
│       ├── poiseuille.py      # channel Poiseuille case
│       └── kelvin_helmholtz.py
├── tests/                     # pytest suite (CI: .github/workflows/tests.yml)
└── outputs/                   # gitignored; one timestamped dir per run
```

- `lbm_ai/lbm.py` — D2Q9 constants (`c`, `w`, `opp`), `equilibrium()`,
  `collision_operator_BGK()` (the single collision path, with optional
  forcing), `streaming_operator()` (via `np.roll`),
  `macroscopic_observables()` -> `rho, u`.
- `lbm_ai/boundaries.py` — boundary conditions on boolean solid masks:
  - `BCs_no_slip(f, mask)` — half-way bounce-back, `f_i <- f_opp(i)`,
  - `BCs_free_slip(f, mask)` — specular reflection (normal velocity component
    reverses, tangential preserved); on y-normal (top/bottom) walls swaps
    2<->4, 5<->8, 6<->7, on x-normal (left/right) walls swaps 1<->3, 5<->6,
    7<->8. The mask must be axis-aligned; the wall normal is inferred from it
    and a non-axis-aligned mask raises `ValueError`.
  - `BCs_check_mask(f, mask)` — validates the mask shape against `f`,
    raising `ValueError` on mismatch.
  - Periodic wrap-around in the streaming direction is already implied by
    `np.roll` and needs no explicit hook.
- `lbm_ai/simulation.py` — `Simulation(nx, ny, tau, rho=1.0, force=None)`
  holding `f`; `boundaries` is a list of `(mask, bc)` pairs applied in order
  after collision (default `[(sim.wall, BCs_no_slip)]`); `initialize(rho, u)`
  sets `f = equilibrium(rho, u)`; `step()` = collide -> boundaries -> stream;
  `run(n_steps)`; `flow_observables()` -> `(rho, u, u_max, mean_ux)`; `nu`
  property with `nu = (tau - 0.5)/3`. The constructor validates positive grid
  sizes, `tau > 0.5`, `rho > 0`, and the force shape `(2, ny, nx)`, and
  initializes `f = equilibrium(rho, 0)`.
- `lbm_ai/runner.py` — the single main loop: `run_case(case, cfg)` builds the
  simulation via `case.build(cfg)`, steps it, logs `case.diagnostics(sim)`
  every `cfg.log_every` steps, captures `case.snapshot(sim)` at step 0, every
  `cfg.snapshot_every` steps and the final step, and writes
  `<outdir>/<YYYYmmdd-HHMMSS>/{history.csv, config.json, final.npz,
  snapshots.npz}` (plus PNGs via `case.finalize` when `--plot` is given).
- `lbm_ai/cases/` — one module per scenario. A case provides `Config` (a
  `CaseConfig` dataclass), `build(cfg) -> Simulation`,
  `diagnostics(sim) -> dict`, and optionally `snapshot(sim)` and
  `finalize(sim, history, snapshots, cfg, outdir)`. Cases contain no time
  loop, no argparse and no matplotlib boilerplate.
- `lbm_ai/cli.py` — `python run.py <case> [--set KEY=VALUE ...] [--plot]`;
  also `python -m lbm_ai.cli ...` and the installed `lbm-run ...` script.
- `tests/` — pytest suite run in CI by `.github/workflows/tests.yml`.

## Run

```
pip install -r requirements.txt
python run.py poiseuille                 # channel Poiseuille demo
python run.py kelvin_helmholtz           # periodic Kelvin-Helmholtz demo
python run.py poiseuille --set steps=2000 --set nx=32 --set ny=16
python run.py kelvin_helmholtz --set u0=0.06 --plot
```

Every run writes its outputs to a fresh timestamped directory under
`outputs/<case>/<YYYYmmdd-HHMMSS>/`. `pip install -e .` additionally provides
the `lbm-run` console script (equivalent to `python run.py`).

### Command migration (old -> new)

| Old command | New command |
| --- | --- |
| `python main.py` | `python run.py poiseuille` |
| `python main.py --plot` | `python run.py poiseuille --plot` |
| `python kelvin_helmholtz.py` | `python run.py kelvin_helmholtz` |
| `python kelvin_helmholtz.py --u0 0.06` | `python run.py kelvin_helmholtz --set u0=0.06` |
| `python kelvin_helmholtz.py --plot` | `python run.py kelvin_helmholtz --plot` |
| `python kelvin_helmholtz.py --nx 64 --steps 1000` | `python run.py kelvin_helmholtz --set nx=64 --set steps=1000` |

Any `Config` field can be overridden with `--set KEY=VALUE`; `Optional`
fields accept `none` (e.g. `--set delta=none`), and `--plot` is a flag, not
a `--set` option.

## Add a new case

1. Copy `lbm_ai/cases/poiseuille.py` to `lbm_ai/cases/my_case.py`, subclass
   `CaseConfig` for your `Config`, and fill in `build(cfg)`,
   `diagnostics(sim)`, and optionally `snapshot(sim)` (fields captured at
   step 0, every `snapshot_every`, and the final step) and
   `finalize(sim, history, snapshots, cfg, outdir)` (plots/summary, only run
   with `--plot`, using the helpers in `lbm_ai/plotting.py`).
2. Register the module in `lbm_ai/cases/__init__.py`:
   `CASES = {"poiseuille": poiseuille, "kelvin_helmholtz": kelvin_helmholtz, "my_case": my_case}`.
3. It is immediately runnable and configurable —
   `python run.py my_case --set steps=100 --plot` — and automatically
   smoke-tested by `tests/test_cases.py`, which runs every registered case.

## Tests

```
pip install pytest
python -m pytest -q
```

The suite covers particle (mass) conservation over many steps (for `rho = 1.0`
and `rho = 1.2`), the boundary conditions (no-slip bounce-back mass
conservation, free-slip specular reflection on axis-aligned walls, mask-shape
and non-axis-aligned `ValueError`s), the Kelvin-Helmholtz case (initial
condition, mass conservation, instability growth, snapshot cadence), and a
smoke run of every registered case through `run_case`.

CI runs the suite on Python 3.11/3.12/3.13 with a pinned NumPy.

## Plots

`--plot` on any case is the only part that needs matplotlib — an optional
dependency (`pip install -e .[plot]` or `pip install matplotlib`), not part
of the runtime dependencies (`requirements.txt` stays NumPy-only). Plots are
saved with the headless Agg backend into the run's `outputs/` directory:

```
python run.py poiseuille --plot          # flow_contour / density_contour / velocity_profile PNGs
python run.py kelvin_helmholtz --plot    # kh_{vorticity,velocity_x,velocity_y}_<step>.png + kh_energy.png
```

## Demo: channel Poiseuille

`python run.py poiseuille` runs channel Poiseuille flow: `nx=64`, `ny=32`,
`tau=0.5005` (so `nu = (0.5005 - 0.5)/3 = 1.67e-4`), `rho=1.0`, periodic in x,
no-slip at the top/bottom walls (boolean mask rows), constant body force
`F_x = 1e-5` per node, for `N = 50000` steps from rest. Each run prints one
`step / mass / u_max / mean_ux` row every 5000 steps and writes
`outputs/poiseuille/<timestamp>/{history.csv, config.json, final.npz}`.

Real output of the default run (head/tail):

```
step=0.000000e+00  mass=2.048000e+03  u_max=0.000000e+00  mean_ux=0.000000e+00
step=5.000000e+03  mass=2.048000e+03  u_max=5.005489e-02  mean_ux=4.542156e-02
...
step=5.000000e+04  mass=2.048000e+03  u_max=4.999892e-01  mean_ux=4.115337e-01
```

Total mass is conserved exactly, and with the tiny viscosity the run is still
in the ballistic transient where each step adds momentum `F` per node, so
`u_max ~ F * t = 1e-5 * 50000 = 0.5`, matching the measured `0.4999`. In a
steady channel with larger `nu` the profile is parabolic with the analytic
centerline `u_max = F H^2/(8 nu)`, `H = ny` (see the Wall-location convention
above); `--plot` prints this comparison and saves the profile.

To run the channel with free-slip top/bottom walls instead, change the
boundaries in the case (or in your own script):

```python
from lbm_ai.boundaries import BCs_free_slip
sim.boundaries = [(sim.wall, BCs_free_slip)]
```

## Demo: Kelvin-Helmholtz

`python run.py kelvin_helmholtz` runs a 2D Kelvin-Helmholtz instability in a
fully periodic box (no walls, no body force): two counter-flowing streams
`u_x(y) = u0 tanh((y - ny/2)/delta)` plus a small seed perturbation
`u_y(x) = amplitude sin(2 pi x / nx)`, with `nx=ny=128`, `tau=0.6`, `u0=0.05`,
`delta = ny/12`, `amplitude = 0.01*u0`, for 10000 steps. It prints mass
(conserved), kinetic energy, enstrophy, max |u| (stays < 0.1) and max |u_y|
(grows as the instability rolls up) every 500 steps, and stores
velocity/vorticity snapshots at step 0, every 1000 steps, and the final step.

```
python run.py kelvin_helmholtz
python run.py kelvin_helmholtz --plot   # also saves contour PNGs per snapshot + kh_energy.png
```

## License

MIT (see `LICENSE`).
