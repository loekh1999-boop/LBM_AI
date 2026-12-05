"""Tests for boundary conditions on boolean masks: shape checks, mass conservation, swaps."""

import numpy as np
import pytest

from lbm_ai.boundaries import BCs_check_mask, BCs_free_slip, BCs_no_slip
from lbm_ai.core import opp


def test_check_mask_wrong_shape_raises():
    """A mask whose shape does not match the spatial shape of f is rejected."""
    f = np.zeros((9, 8, 8))
    with pytest.raises(ValueError):
        BCs_check_mask(f, np.zeros((7, 8), dtype=bool))
    with pytest.raises(ValueError):
        BCs_check_mask(f, np.zeros((8, 8, 1), dtype=bool))


def test_no_slip_conserves_mass_on_bounce_back():
    """Bounce-back only permutes populations on solid nodes, so the total mass is unchanged."""
    rng = np.random.default_rng(1)
    f = rng.normal(size=(9, 8, 8)) + 5.0  # strictly positive populations
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, :] = True
    mask[-1, :] = True
    g = BCs_no_slip(f, mask)
    assert np.allclose(g[:, mask], f[opp][:, mask])
    assert g.sum() == pytest.approx(f.sum(), rel=1e-14)


def test_free_slip_axis_aligned_swaps():
    """Free-slip on an axis-aligned wall swaps the specular pairs and leaves the rest unchanged."""
    rng = np.random.default_rng(2)
    f = rng.normal(size=(9, 8, 8))
    # y-normal (top/bottom) wall: mask constant along x
    mask_y = np.zeros((8, 8), dtype=bool)
    mask_y[0, :] = True
    g = BCs_free_slip(f, mask_y)
    y_swap = {2: 4, 4: 2, 5: 8, 8: 5, 6: 7, 7: 6}
    for i, j in y_swap.items():
        assert np.allclose(g[i, mask_y], f[j, mask_y])
    for i in (0, 1, 3):  # rest and tangential populations unchanged
        assert np.array_equal(g[i, mask_y], f[i, mask_y])
    assert np.array_equal(g[:, ~mask_y], f[:, ~mask_y])
    # x-normal (left/right) wall: mask constant along y
    mask_x = np.zeros((8, 8), dtype=bool)
    mask_x[:, 0] = True
    g = BCs_free_slip(f, mask_x)
    x_swap = {1: 3, 3: 1, 5: 6, 6: 5, 7: 8, 8: 7}
    for i, j in x_swap.items():
        assert np.allclose(g[i, mask_x], f[j, mask_x])
    for i in (0, 2, 4):
        assert np.array_equal(g[i, mask_x], f[i, mask_x])
    assert np.array_equal(g[:, ~mask_x], f[:, ~mask_x])


def test_free_slip_non_axis_aligned_mask_raises():
    """Non-axis-aligned free-slip masks are rejected."""
    f = np.zeros((9, 8, 8))
    mask = np.zeros((8, 8), dtype=bool)
    mask[2, 3] = True
    mask[5, 6] = True  # scattered cells: constant along neither axis
    with pytest.raises(ValueError):
        BCs_free_slip(f, mask)
