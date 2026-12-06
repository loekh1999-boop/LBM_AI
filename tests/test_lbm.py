"""Tests for the D2Q9 BGK LBM framework: mass conservation and boundary conditions."""
import numpy as np
import pytest

from lbm_ai.core import macroscopic_observables, opp
from lbm_ai.boundaries import BCs_free_slip, BCs_no_slip
from lbm_ai.simulation import Simulation


def make_channel(nx, ny, tau, f_x, rho=1.0):
    """Channel with periodic x and solid top/bottom rows, forced in x."""
    force = np.zeros((2, ny, nx))
    force[0] = f_x
    sim = Simulation(nx, ny, tau, rho=rho, force=force)
    sim.wall[0, :] = True
    sim.wall[-1, :] = True
    return sim


@pytest.mark.parametrize("rho", [1.0, 1.2])
def test_mass_conservation(rho):
    """Total mass is conserved to machine precision over many steps, for any rho."""
    sim = make_channel(32, 16, 0.8, 1e-5, rho=rho)
    mass0 = macroscopic_observables(sim.f)[0].sum()
    sim.run(500)
    mass1 = macroscopic_observables(sim.f)[0].sum()
    assert abs(mass1 - mass0) <= 1e-12 * mass0


def test_no_slip_bounce_back():
    """No-slip on solid nodes replaces f_i by f_opp(i) and leaves fluid nodes untouched."""
    rng = np.random.default_rng(0)
    f = rng.normal(size=(9, 8, 8))
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, :] = True
    mask[-1, :] = True
    g = BCs_no_slip(f, mask)
    assert np.allclose(g[:, mask], f[opp][:, mask])
    assert np.array_equal(g[:, ~mask], f[:, ~mask])


def test_free_slip_specular_reflection():
    """Free-slip on a y-normal wall swaps the specular pairs and leaves the rest unchanged."""
    rng = np.random.default_rng(0)
    f = rng.normal(size=(9, 8, 8))
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, :] = True  # bottom wall: y-normal
    g = BCs_free_slip(f, mask)
    y_swap = {2: 4, 4: 2, 5: 8, 8: 5, 6: 7, 7: 6}
    for i, j in y_swap.items():
        assert np.allclose(g[i, mask], f[j, mask])
    for i in (0, 1, 3):  # rest and tangential populations unchanged
        assert np.array_equal(g[i, mask], f[i, mask])
    assert np.array_equal(g[:, ~mask], f[:, ~mask])


def test_free_slip_invalid_mask_raises():
    """Non-axis-aligned free-slip masks are rejected."""
    f = np.zeros((9, 8, 8))
    mask = np.zeros((8, 8), dtype=bool)
    mask[2, 3] = True
    mask[5, 6] = True  # scattered cells: constant along neither axis
    with pytest.raises(ValueError):
        BCs_free_slip(f, mask)
