"""Tests for the Kelvin-Helmholtz case: initial condition, mass conservation, instability growth."""

import numpy as np

from lbm_ai.cases import kelvin_helmholtz
from lbm_ai.runner import run_case


def _run(tmp_path, **overrides):
    overrides.setdefault("outdir", str(tmp_path / "kelvin_helmholtz"))
    cfg = kelvin_helmholtz.Config(**overrides)
    return run_case(kelvin_helmholtz, cfg)


def test_initial_velocity_shape_and_low_mach():
    """initial_velocity returns u of shape (2, ny, nx) with max |u| below the low-Mach limit."""
    nx, ny = 128, 128
    u0 = 0.05
    u = kelvin_helmholtz.initial_velocity(nx, ny, u0=u0, delta=ny / 25.0, amplitude=0.01 * u0)
    assert u.shape == (2, ny, nx)
    speed = np.sqrt(np.sum(u * u, axis=0))
    assert speed.max() < 0.1


def test_mass_conservation_periodic_kh(tmp_path):
    """Total mass is conserved to ~1e-12 relative over a few hundred steps of the periodic KH setup."""
    _, history, _ = _run(tmp_path, nx=64, ny=64, tau=0.6, u0=0.05, delta=64 / 25.0,
                         amplitude=5e-4, steps=500, log_every=100)
    mass0, mass1 = history[0]["mass"], history[-1]["mass"]
    assert abs(mass1 - mass0) <= 1e-12 * mass0


def test_instability_grows(tmp_path):
    """On 128x128 with default parameters, max |u_y| grows by a clear factor after ~3000 steps."""
    _, history, _ = _run(tmp_path, nx=128, ny=128, tau=0.6, u0=0.05, delta=128 / 25.0,
                         amplitude=5e-4, steps=3000, log_every=500)
    uy0, uy1 = history[0]["uy_max"], history[-1]["uy_max"]
    assert history[-1]["u_max"] < 0.1  # stays in the low-Mach regime
    assert uy1 > 3.0 * uy0


def test_snapshots_follow_interval_and_include_final_step(tmp_path):
    """Velocity and vorticity snapshots are captured every interval and at a partial final step."""
    _, history, snapshots = _run(tmp_path, nx=16, ny=16, tau=0.6, steps=11,
                                 log_every=4, snapshot_every=5)

    assert list(snapshots["step"]) == [0, 5, 10, 11]
    assert len(snapshots["velocity"]) == len(snapshots["vorticity"]) == 4
    assert all(velocity.shape == (2, 16, 16) for velocity in snapshots["velocity"])
    assert all(omega.shape == (16, 16) for omega in snapshots["vorticity"])
