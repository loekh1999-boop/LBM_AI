"""Tests for the D2Q9 BGK LBM framework."""
import numpy as np
import pytest

from lbm import macroscopic_observables
from boundaries import BCs_free_slip, BCs_no_slip
from simulation import Simulation


def make_channel(nx, ny, tau, f_x, boundary=BCs_no_slip):
    """Channel with periodic x and solid top/bottom rows, forced in x."""
    force = np.zeros((2, ny, nx))
    force[0] = f_x
    sim = Simulation(nx, ny, tau, force=force)
    sim.wall[0, :] = True
    sim.wall[-1, :] = True
    sim.boundary = boundary
    return sim


def test_mass_conservation():
    """Total mass is conserved to machine precision over many steps."""
    sim = make_channel(32, 16, 0.8, 1e-5)
    mass0 = macroscopic_observables(sim.f)[0].sum()
    sim.run(500)
    mass1 = macroscopic_observables(sim.f)[0].sum()
    assert abs(mass1 - mass0) <= 1e-12 * mass0


def test_poiseuille_parabolic():
    """Steady forced channel flow is parabolic with u_max near the analytic value.

    Wall-location convention: half-way bounce-back puts the wall planes at
    y = -0.5 and y = ny - 0.5, so the effective channel height is H = ny and
    u_max = F H^2 / (8 nu). The shifted-velocity forcing is only first-order
    in F, so a 20% tolerance is used.
    """
    nx, ny, tau, f_x = 32, 16, 0.8, 1e-5
    nu = (tau - 0.5) / 3.0
    sim = make_channel(nx, ny, tau, f_x)
    sim.run(20000)
    _, u, u_max, _ = sim.flow_observables()
    prof = u[0, :, nx // 2]
    a, _, _ = np.polyfit(np.arange(ny), prof, 2)
    resid = prof - np.polyval(np.polyfit(np.arange(ny), prof, 2), np.arange(ny))
    assert a < 0.0  # concave down
    assert np.max(np.abs(resid)) < 0.02 * u_max  # parabolic to 2%
    u_max_exact = f_x * ny ** 2 / (8.0 * nu)
    assert abs(u_max - u_max_exact) / u_max_exact < 0.20


def test_free_slip_produces_slip():
    """Free-slip walls give a plug-like (slipping) profile instead of no-slip."""
    sim = make_channel(32, 16, 0.8, 1e-5, boundary=BCs_free_slip)
    sim.run(2000)
    _, u, _, _ = sim.flow_observables()
    prof = u[0, 1:-1, 16]  # u_x over fluid rows only
    assert prof.min() > 0.9 * prof.max()  # nearly uniform -> wall slip


def test_free_slip_invalid_mask_raises():
    """Non-axis-aligned free-slip masks are rejected."""
    f = np.zeros((9, 8, 8))
    mask = np.zeros((8, 8), dtype=bool)
    mask[2, 3] = True
    mask[5, 6] = True  # scattered cells: constant along neither axis
    with pytest.raises(ValueError):
        BCs_free_slip(f, mask)


def test_free_slip_axis_aligned_masks_ok():
    """Row (top/bottom) and column (left/right) masks are accepted."""
    f = np.random.default_rng(0).normal(size=(9, 8, 8))
    row_mask = np.zeros((8, 8), dtype=bool)
    row_mask[0, :] = True
    col_mask = np.zeros((8, 8), dtype=bool)
    col_mask[:, -1] = True
    assert BCs_free_slip(f, row_mask).shape == f.shape
    assert BCs_free_slip(f, col_mask).shape == f.shape


def test_invalid_constructor_args_raise():
    """Non-positive grids, tau <= 0.5 and wrong force shape are rejected."""
    with pytest.raises(ValueError):
        Simulation(0, 10, 0.8)
    with pytest.raises(ValueError):
        Simulation(10, -3, 0.8)
    with pytest.raises(ValueError):
        Simulation(10, 10, 0.5)
    with pytest.raises(ValueError):
        Simulation(10, 10, 0.8, force=np.zeros((2, 5, 5)))


def test_macros_zero_density_is_finite():
    """macroscopic_observables() does not divide by zero when rho = 0."""
    rho, u = macroscopic_observables(np.zeros((9, 4, 4)))
    assert np.all(rho == 0.0)
    assert np.all(np.isfinite(u))
