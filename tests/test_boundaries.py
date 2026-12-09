"""Tests for boundary conditions on boolean masks: shape checks, half-way
bounce-back reconstruction, half-way specular reflection."""

import numpy as np
import pytest

from lbm_ai.boundaries import BCs_check_mask, BCs_free_slip, BCs_no_slip


def test_check_mask_wrong_shape_raises():
    """A mask whose shape does not match the spatial shape of f is rejected."""
    f = np.zeros((9, 8, 8))
    with pytest.raises(ValueError):
        BCs_check_mask(f, np.zeros((7, 8), dtype=bool))
    with pytest.raises(ValueError):
        BCs_check_mask(f, np.zeros((8, 8, 1), dtype=bool))


def test_no_slip_half_way_bounce_back():
    """Half-way bounce-back: wall-facing populations at boundary fluid nodes are
    refilled from the same node's post-collision outgoing populations (no
    tangential shift); everything streamed from a fluid node is untouched."""
    rng = np.random.default_rng(1)
    f = rng.normal(size=(9, 8, 8)) + 5.0       # streamed state (garbage where it came from solids)
    f_post = rng.normal(size=(9, 8, 8)) + 5.0  # post-collision, pre-streaming state
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, :] = True                          # no-slip bottom wall row
    mask[-1, :] = True                         # no-slip top wall row
    g = BCs_no_slip(f, f_post, mask)
    # populations sent toward the bottom wall return to the same node, opposite direction
    assert np.allclose(g[2, 1, :], f_post[4, 1, :])  # f_2 at row 1 <- f_4 sent down by row 1
    assert np.allclose(g[5, 1, :], f_post[7, 1, :])  # f_5 at row 1 <- f_7 sent down-left by row 1
    assert np.allclose(g[6, 1, :], f_post[8, 1, :])  # f_6 at row 1 <- f_8 sent down-right by row 1
    # mirrored relations at the top boundary fluid row
    assert np.allclose(g[4, -2, :], f_post[2, -2, :])  # f_4 at row ny-2 <- f_2 sent up by row ny-2
    assert np.allclose(g[7, -2, :], f_post[5, -2, :])  # f_7 at row ny-2 <- f_5 sent up-right
    assert np.allclose(g[8, -2, :], f_post[6, -2, :])  # f_8 at row ny-2 <- f_6 sent up-left
    # solid nodes and interior fluid nodes are unchanged
    assert np.array_equal(g[:, mask], f[:, mask])
    assert np.array_equal(g[:, 2:-2, :], f[:, 2:-2, :])
    # only the wall-facing populations at the boundary fluid nodes differ from f
    changed = (g != f) & ~mask[None, :, :]
    assert changed.sum() == 6 * 8  # exactly f_2/f_5/f_6 at row 1 and f_4/f_7/f_8 at row ny-2


def test_free_slip_half_way_specular_reflection():
    """Half-way specular reflection: the normal velocity component reverses, the
    tangential component is preserved, so diagonal populations return to the
    neighbouring node shifted along the wall (periodic wrap in x)."""
    rng = np.random.default_rng(2)
    f = rng.normal(size=(9, 8, 8))             # streamed state (garbage where it came from solids)
    f_post = rng.normal(size=(9, 8, 8))        # post-collision, pre-streaming state

    # y-normal (top/bottom) walls: mask constant along x
    mask_y = np.zeros((8, 8), dtype=bool)
    mask_y[0, :] = True                        # bottom wall row
    mask_y[-1, :] = True                       # top wall row
    g = BCs_free_slip(f, f_post, mask_y)
    below, above = 1, -2                       # boundary fluid rows next to each wall
    assert np.allclose(g[2, below], f_post[4, below])                        # (0,-1) <- (0,+1), same node
    assert np.allclose(g[5, below], np.roll(f_post[8], 1, axis=1)[below])    # (1,-1) <- (1,+1) from x - 1
    assert np.allclose(g[6, below], np.roll(f_post[7], -1, axis=1)[below])   # (-1,-1) <- (-1,+1) from x + 1
    assert np.allclose(g[4, above], f_post[2, above])                        # (0,+1) <- (0,-1), same node
    assert np.allclose(g[7, above], np.roll(f_post[6], -1, axis=1)[above])  # (-1,+1) <- (-1,-1) from x + 1
    assert np.allclose(g[8, above], np.roll(f_post[5], 1, axis=1)[above])   # (1,+1) <- (1,-1) from x - 1
    # solid nodes and interior fluid nodes are unchanged
    assert np.array_equal(g[:, mask_y], f[:, mask_y])
    assert np.array_equal(g[:, 2:-2, :], f[:, 2:-2, :])
    # only the wall-facing populations at the boundary fluid nodes differ from f
    changed = (g != f) & ~mask_y[None, :, :]
    assert changed.sum() == 6 * 8

    # x-normal (left/right) walls: mask constant along y
    mask_x = np.zeros((8, 8), dtype=bool)
    mask_x[:, 0] = True                        # left wall column
    mask_x[:, -1] = True                       # right wall column
    g = BCs_free_slip(f, f_post, mask_x)
    left, right = 1, -2                         # boundary fluid columns next to each wall
    assert np.allclose(g[1, :, left], f_post[3, :, left])                        # (+1,0) <- (-1,0), same node
    assert np.allclose(g[5, :, left], np.roll(f_post[6], 1, axis=0)[:, left])   # (+1,+1) <- (-1,+1) from y - 1
    assert np.allclose(g[8, :, left], np.roll(f_post[7], -1, axis=0)[:, left])  # (+1,-1) <- (-1,-1) from y + 1
    assert np.allclose(g[3, :, right], f_post[1, :, right])                      # (-1,0) <- (+1,0), same node
    assert np.allclose(g[6, :, right], np.roll(f_post[5], 1, axis=0)[:, right])  # (-1,+1) <- (+1,+1) from y - 1
    assert np.allclose(g[7, :, right], np.roll(f_post[8], -1, axis=0)[:, right]) # (-1,-1) <- (+1,-1) from y + 1
    # solid nodes and interior fluid nodes are unchanged
    assert np.array_equal(g[:, mask_x], f[:, mask_x])
    assert np.array_equal(g[:, :, 2:-2], f[:, :, 2:-2])
    changed = (g != f) & ~mask_x[None, :, :]
    assert changed.sum() == 6 * 8


def test_free_slip_non_axis_aligned_mask_raises():
    """Non-axis-aligned free-slip masks are rejected."""
    f = np.zeros((9, 8, 8))
    f_post = np.zeros((9, 8, 8))
    mask = np.zeros((8, 8), dtype=bool)
    mask[2, 3] = True
    mask[5, 6] = True  # scattered cells: constant along neither axis
    with pytest.raises(ValueError):
        BCs_free_slip(f, f_post, mask)
