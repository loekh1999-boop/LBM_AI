"""Boundary conditions applied on boolean solid masks (shape (ny, nx))."""
import numpy as np

from lbm import opp

# Specular-reflection swap pairs: y-normal walls (top/bottom), x-normal walls.
_Y_SWAP = {2: 4, 4: 2, 5: 8, 8: 5, 6: 7, 7: 6}
_X_SWAP = {1: 3, 3: 1, 5: 6, 6: 5, 7: 8, 8: 7}


def _check_mask(f, mask):
    """Return mask as a boolean array, requiring it to match the spatial shape of f."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != f.shape[1:]:
        raise ValueError(f"mask shape {mask.shape} does not match f spatial shape {f.shape[1:]}")
    return mask


def apply_periodic(f):
    """Periodic wrap-around; already implied by np.roll streaming, explicit no-op hook."""
    return f


def apply_no_slip(f, mask):
    """Half-way bounce-back on solid nodes: f_i <- f_opp(i)."""
    mask = _check_mask(f, mask)
    g = f.copy()
    g[:, mask] = f[opp][:, mask]
    return g


def apply_free_slip(f, mask):
    """Specular reflection on solid nodes; wall normal inferred from the mask.

    The mask must be axis-aligned (constant along x for top/bottom walls or along
    y for left/right walls); raises ValueError otherwise.
    """
    mask = _check_mask(f, mask)
    g = f.copy()
    if np.all(mask == mask[:, :1]):  # constant along x -> y-normal (top/bottom) walls
        swaps = _Y_SWAP
    elif np.all(mask == mask[:1, :]):  # constant along y -> x-normal (left/right) walls
        swaps = _X_SWAP
    else:
        raise ValueError("free-slip mask must be constant along x or y (axis-aligned wall)")
    for i, j in swaps.items():
        g[i, mask] = f[j, mask]
    return g
