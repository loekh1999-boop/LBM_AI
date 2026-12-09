"""Boundary conditions applied after streaming, on the fluid nodes adjacent to
the boolean solid masks (shape (ny, nx)): each scheme reconstructs the
populations that streamed in from inside the solid."""
import numpy as np

from .core import c, opp


def BCs_check_mask(f, mask):
    """Return mask as a boolean array, requiring it to match the spatial shape of f."""
    mask = np.asarray(mask, dtype=bool)                     # accept any array-like, cast to bool
    if mask.shape != f.shape[1:]:                           # mask must cover the same (ny, nx) grid as f
        raise ValueError(f"mask shape {mask.shape} does not match f spatial shape {f.shape[1:]}")  # reject mismatch
    return mask                                             # validated boolean mask


def BCs_no_slip(f, f_post, mask):
    """Half-way bounce-back: a population leaving a fluid node toward the wall
    returns to the same node with opposite direction one step later, so the
    effective wall plane sits half a lattice spacing outside the solid mask."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    g = f.copy()                                            # start from the streamed state, overwrite in place
    for i in range(1, 9):                                   # all eight moving directions (rest is untouched)
        nb = np.roll(mask, shift=(-c[i, 1], -c[i, 0]), axis=(0, 1))  # True where the node x + c_i is solid
        target = nb & ~mask                                 # fluid nodes facing a wall in direction i
        g[opp[i], target] = f_post[i, target]               # population sent toward the wall comes back opposite
    return g                                                # post-boundary state


def BCs_free_slip(f, f_post, mask):
    """Half-way specular reflection on fluid nodes next to an axis-aligned wall:
    the normal velocity component reverses, the tangential component is preserved."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    g = f.copy()                                            # start from the streamed state, overwrite in place
    if np.all(mask == mask[:, :1]):                         # mask constant along x -> y-normal (top/bottom) walls
        below = np.roll(mask, 1, axis=0) & ~mask            # fluid nodes with a solid node at y - 1
        above = np.roll(mask, -1, axis=0) & ~mask           # fluid nodes with a solid node at y + 1
        g[2, below] = f_post[4, below]                      # (0,-1) <- (0,+1) sent down: same node, normal reverses
        g[5, below] = np.roll(f_post[8], 1, axis=1)[below]  # (1,-1) <- (1,+1) from x - 1: tangential drift preserved
        g[6, below] = np.roll(f_post[7], -1, axis=1)[below] # (-1,-1) <- (-1,+1) from x + 1: tangential drift preserved
        g[4, above] = f_post[2, above]                       # (0,+1) <- (0,-1) sent up: same node, normal reverses
        g[7, above] = np.roll(f_post[6], -1, axis=1)[above]  # (-1,+1) <- (-1,-1) from x + 1: tangential drift preserved
        g[8, above] = np.roll(f_post[5], 1, axis=1)[above]  # (1,+1) <- (1,-1) from x - 1: tangential drift preserved
    elif np.all(mask == mask[:1, :]):                        # mask constant along y -> x-normal (left/right) walls
        left = np.roll(mask, 1, axis=1) & ~mask              # fluid nodes with a solid node at x - 1
        right = np.roll(mask, -1, axis=1) & ~mask            # fluid nodes with a solid node at x + 1
        g[1, left] = f_post[3, left]                         # (1,0) <- (-1,0) sent toward a left wall: same node
        g[5, left] = np.roll(f_post[6], 1, axis=0)[left]     # (1,+1) <- (-1,+1) from y - 1: tangential drift preserved
        g[8, left] = np.roll(f_post[7], -1, axis=0)[left]    # (1,-1) <- (-1,-1) from y + 1: tangential drift preserved
        g[3, right] = f_post[1, right]                       # (-1,0) <- (1,0) sent toward a right wall: same node
        g[6, right] = np.roll(f_post[5], 1, axis=0)[right]   # (-1,+1) <- (1,+1) from y - 1: tangential drift preserved
        g[7, right] = np.roll(f_post[8], -1, axis=0)[right]  # (-1,-1) <- (1,-1) from y + 1: tangential drift preserved
    else:
        raise ValueError("free-slip mask must be constant along x or y (axis-aligned wall)")  # reject generic masks
    return g                                                 # post-boundary state
