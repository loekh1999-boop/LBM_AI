"""Simulation driver: one step = collide -> stream -> boundaries."""
from typing import Callable

import numpy as np

from .core import c, w, equilibrium, macroscopic_observables, _roll_into
from .boundaries import BCs_no_slip, BCs_free_slip, _no_slip_targets, _free_slip_targets


class Simulation:
    """D2Q9 BGK simulation on an (nx, ny) grid; f has shape (9, ny, nx).
    One step = collide -> stream -> boundaries, with boundary conditions applied
    after streaming on the fluid nodes adjacent to the solid masks. The step is
    fused over two preallocated population buffers (self.f and self._f_post)
    with in-place (out=) arithmetic, so the steady-state step allocates no
    population arrays; streaming is an allocation-free block-slice roll and the
    boundary target masks are cached per boundary configuration."""

    def __init__(self, nx, ny, tau, rho=1.0, force=None):
        """Init with uniform density rho at rest; force is an optional (2, ny, nx) body force."""
        if not (isinstance(nx, (int, np.integer)) and isinstance(ny, (int, np.integer))) \
                or nx <= 0 or ny <= 0:
            raise ValueError(f"nx and ny must be positive integers, got ({nx}, {ny})")
        if not np.isscalar(tau) or tau <= 0.5:
            raise ValueError(f"tau must be a scalar > 0.5 so nu = (tau - 0.5)/3 > 0, got {tau}")
        if not np.isscalar(rho) or rho <= 0.0:
            raise ValueError(f"rho must be a positive scalar, got {rho}")
        self.nx, self.ny, self.tau, self.rho = int(nx), int(ny), float(tau), float(rho)
        if force is None:
            self.force = np.zeros((2, ny, nx))
        else:
            force = np.asarray(force, dtype=float)
            if force.shape != (2, ny, nx):
                raise ValueError(f"force must have shape (2, {ny}, {nx}), got {force.shape}")
            self.force = force
        self.wall = np.zeros((ny, nx), dtype=bool)
        # list of (mask, bc) pairs applied in order after streaming; default no-slip on the wall mask
        self.boundaries: list[tuple[np.ndarray, Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]]] = [
            (self.wall, BCs_no_slip)
        ]
        self.f = equilibrium(self.rho, np.zeros((2, ny, nx)))
        self._f_post = None                                    # (9, ny, nx) post-collision buffer, allocated lazily
        self._bufs = None                                      # (ny, nx) scratch buffers for the collide arithmetic
        self._bc_cache = None                                  # cached per-boundary target masks / fast paths
        self._bc_cache_boundaries = None                       # boundaries list the cache was built from
        self._wall_snapshot = None                             # bool copy of self.wall at cache-build time

    @property
    def nu(self):
        """Kinematic viscosity nu = (tau - 0.5)/3."""
        return (self.tau - 0.5) / 3.0

    def initialize(self, rho, u):
        """Set f = equilibrium(rho, u); rho and u may be scalars or fields
        (u of shape (2, ny, nx))."""
        self.f = equilibrium(rho, u)

    def _ensure_buffers(self):
        """Lazily preallocate the post-collision buffer and the scratch fields."""
        if self._f_post is None:                               # first use: allocate once
            self._f_post = np.empty_like(self.f)               # post-collision populations (9, ny, nx)
            self._bufs = {                                     # (ny, nx) scratch fields for the collide math
                "u": np.empty((2, self.ny, self.nx)),          # velocity moments (u_x, u_y)
                "rho": np.empty((self.ny, self.nx)),           # density
                "cu": np.empty((self.ny, self.nx)),            # c_i . u for the current direction
                "feq": np.empty((self.ny, self.nx)),           # equilibrium expression for the current direction
                "usq": np.empty((self.ny, self.nx)),           # 1.5 * (u_x^2 + u_y^2)
                "s1": np.empty((self.ny, self.nx)),           # generic scratch 1
                "s2": np.empty((self.ny, self.nx)),           # generic scratch 2
            }

    def _rebuild_bc_cache(self):
        """Build the boundary cache: the union solid mask, a wall snapshot, and a
        per-boundary fast path (cached target masks for the built-in BCs, or the
        generic hook for anything else)."""
        solid = np.zeros((self.ny, self.nx), dtype=bool)       # union of all boundary masks
        entries = []                                           # one cached entry per (mask, bc) pair
        for mask, bc in self.boundaries:                       # collect in application order
            solid |= mask                                       # merge each mask into the union
            if bc is BCs_no_slip:                               # built-in bounce-back: cache its targets
                entries.append(("no_slip", _no_slip_targets(mask), mask))  # cached (i, opp[i], fluid mask) triples
            elif bc is BCs_free_slip:                           # built-in specular: cache its neighbor masks
                entries.append(("free_slip", _free_slip_targets(mask), mask))  # cached axis + (near, far) masks
            else:                                               # custom hook: fall back unchanged at step time
                entries.append(("generic", bc, mask))
        self._bc_cache = (solid, ~solid, entries)               # (union, fluid, per-boundary entries)
        self._bc_cache_boundaries = self.boundaries             # remember which list the cache belongs to
        self._wall_snapshot = self.wall.copy()                  # remember the wall state the cache was built from

    def _ensure_bc_cache(self):
        """Rebuild the boundary cache if the boundary configuration changed."""
        if (self._bc_cache is None                              # no cache yet (first step)
                or self._bc_cache_boundaries is not self.boundaries  # boundaries list was reassigned
                or np.any(self.wall != self._wall_snapshot)):   # wall mask was mutated in place
            self._rebuild_bc_cache()                            # rebuild targets for the new configuration

    def _collide_into_f_post(self):
        """BGK collide (with the shifted-equilibrium force) from self.f into
        self._f_post, using only preallocated scratch buffers (out= arithmetic)."""
        b = self._bufs                                          # shorthand for the scratch fields
        f, fp = self.f, self._f_post                            # read and write populations
        rho, u = b["rho"], b["u"]                               # density and velocity scratch
        np.sum(f, axis=0, out=rho)                             # rho = sum f_i (zeroth moment)
        ux, uy = u[0], u[1]                                     # velocity views (u_x, u_y)
        mx, my = b["s1"], b["s2"]                              # raw moment scratch (sum f_i c_i)
        np.add(f[1], f[5], out=mx)                             # x moment: + c_ix = +1 directions
        np.add(mx, f[8], out=mx)                               # ... (1,1) and (1,-1) both carry c_ix = +1
        np.subtract(mx, f[3], out=mx)                          # - c_ix = -1 directions
        np.subtract(mx, f[6], out=mx)                          # ... (-1,1)
        np.subtract(mx, f[7], out=mx)                          # ... (-1,-1)
        np.add(f[2], f[5], out=my)                              # y moment: + c_iy = +1 directions
        np.add(my, f[6], out=my)                               # ... (1,1)
        np.subtract(my, f[4], out=my)                          # - c_iy = -1 directions
        np.subtract(my, f[7], out=my)                          # ... (-1,-1)
        np.subtract(my, f[8], out=my)                          # ... (1,-1)
        ux.fill(0.0)                                            # u = 0 where rho = 0 (same guard as macroscopic_observables)
        uy.fill(0.0)                                            # zeroed before the guarded divide below
        np.divide(mx, rho, out=ux, where=rho > 0.0)            # u_x = moment_x / rho (kept 0 where rho = 0)
        np.divide(my, rho, out=uy, where=rho > 0.0)            # u_y = moment_y / rho (kept 0 where rho = 0)
        # Shifted-equilibrium forcing: u_eq = u + tau*F/rho (same first-order scheme as
        # collision_operator_BGK with force; self.force is zeros when no force was given).
        np.divide(self.force[0], rho, out=b["s1"])             # F_x / rho
        np.multiply(b["s1"], self.tau, out=b["s1"])            # tau * F_x / rho
        np.add(ux, b["s1"], out=ux)                            # u_x_eq = u_x + tau*F_x/rho
        np.divide(self.force[1], rho, out=b["s1"])             # F_y / rho
        np.multiply(b["s1"], self.tau, out=b["s1"])            # tau * F_y / rho
        np.add(uy, b["s1"], out=uy)                            # u_y_eq = u_y + tau*F_y/rho
        # usq = 1.5 * (u_x^2 + u_y^2), shared by all nine equilibrium expressions.
        np.multiply(ux, ux, out=b["s1"])                       # u_x^2
        np.multiply(uy, uy, out=b["s2"])                       # u_y^2
        np.add(b["s1"], b["s2"], out=b["usq"])                 # u_x^2 + u_y^2
        np.multiply(b["usq"], 1.5, out=b["usq"])               # 1.5 * u^2 (same constant as equilibrium())
        for i in range(9):                                      # per population: feq_i and the BGK relaxation
            cx, cy = float(c[i, 0]), float(c[i, 1])             # scalar velocity components of direction i
            cu = b["cu"]                                        # scratch for c_i . u_eq
            np.multiply(ux, cx, out=cu)                         # cx * u_x
            if cy != 0.0:                                       # add cy * u_y only for moving-y directions
                np.multiply(uy, cy, out=b["s1"])               # cy * u_y
                np.add(cu, b["s1"], out=cu)                     # cu = cx*u_x + cy*u_y
            # feq_i = w_i * rho * (1 + 3*cu + 4.5*cu^2 - 1.5*u^2), same constants as equilibrium()
            np.multiply(cu, cu, out=b["s1"])                    # cu^2
            np.multiply(b["s1"], 4.5, out=b["s1"])              # 4.5 * cu^2
            np.multiply(cu, 3.0, out=b["s2"])                   # 3 * cu
            np.add(b["s2"], b["s1"], out=b["s1"])               # 3*cu + 4.5*cu^2
            np.subtract(b["s1"], b["usq"], out=b["s1"])         # ... - 1.5*u^2
            np.add(b["s1"], 1.0, out=b["s1"])                   # 1 + 3*cu + 4.5*cu^2 - 1.5*u^2
            np.multiply(b["s1"], rho, out=b["s1"])              # rho * (...)
            np.multiply(b["s1"], float(w[i]), out=b["feq"])     # feq_i = w_i * rho * (...)
            # BGK relaxation: f_post_i = f_i - (f_i - feq_i)/tau
            np.subtract(f[i], b["feq"], out=fp[i])              # f_i - feq_i
            np.divide(fp[i], self.tau, out=fp[i])               # (f_i - feq_i)/tau
            np.subtract(f[i], fp[i], out=fp[i])                 # f_post_i = f_i - (f_i - feq_i)/tau

    def step(self):
        """One time step: BGK collide (fluid nodes only), stream, then boundary
        conditions. Fused and allocation-free in steady state: collision writes
        into a preallocated post-collision buffer, streaming is an in-place
        block-slice roll, and boundary target masks come from a per-configuration
        cache (rebuilt automatically when wall or boundaries change)."""
        self._ensure_buffers()                                  # lazy one-time buffer allocation
        self._ensure_bc_cache()                                 # rebuild target masks if the BC config changed
        self._collide_into_f_post()                             # collide (and force) into self._f_post
        # Solid nodes are not collided: their populations never influence the fluid, because every
        # population that streams from a solid node into a fluid node is overwritten by the boundary hooks below.
        self._f_post[:, self._bc_cache[0]] = self.f[:, self._bc_cache[0]]  # undo collision+forcing at solid nodes
        for i in range(9):                                      # stream f_post into f (periodic, no np.roll)
            _roll_into(self.f[i], self._f_post[i], c[i, 1], c[i, 0])  # dst[y,x] = src[y - c_iy, x - c_ix]
        for kind, cached, mask in self._bc_cache[2]:           # post-streaming boundary hooks, in order
            if kind == "no_slip":                               # cached bounce-back: write directly into f
                for i, pi, tgt in cached:                       # per cached (direction, return direction, fluid mask)
                    self.f[pi][tgt] = self._f_post[i][tgt]      # population sent toward the wall comes back opposite
            elif kind == "free_slip":                           # cached specular: write directly into f
                fp = self._f_post                               # post-collision state for the rolled diagonals
                axis, (a, bb) = cached                          # wall normal axis and cached (near, far) masks
                if axis == "y":                                 # y-normal (top/bottom) walls
                    below, above = a, bb                       # below: solid at y - 1; above: solid at y + 1
                    self.f[2][below] = fp[4][below]             # (0,-1) <- (0,+1) sent down: normal reverses
                    self.f[5][below] = np.roll(fp[8], 1, axis=1)[below]   # (1,-1) <- (1,+1) from x - 1
                    self.f[6][below] = np.roll(fp[7], -1, axis=1)[below]  # (-1,-1) <- (-1,+1) from x + 1
                    self.f[4][above] = fp[2][above]             # (0,+1) <- (0,-1) sent up: normal reverses
                    self.f[7][above] = np.roll(fp[6], -1, axis=1)[above]  # (-1,+1) <- (-1,-1) from x + 1
                    self.f[8][above] = np.roll(fp[5], 1, axis=1)[above]   # (1,+1) <- (1,-1) from x - 1
                else:                                           # x-normal (left/right) walls
                    left, right = a, bb                         # left: solid at x - 1; right: solid at x + 1
                    self.f[1][left] = fp[3][left]               # (1,0) <- (-1,0) sent toward a left wall
                    self.f[5][left] = np.roll(fp[6], 1, axis=0)[left]     # (1,+1) <- (-1,+1) from y - 1
                    self.f[8][left] = np.roll(fp[7], -1, axis=0)[left]    # (1,-1) <- (-1,-1) from y + 1
                    self.f[3][right] = fp[1][right]             # (-1,0) <- (1,0) sent toward a right wall
                    self.f[6][right] = np.roll(fp[5], 1, axis=0)[right]   # (-1,+1) <- (1,+1) from y - 1
                    self.f[7][right] = np.roll(fp[8], -1, axis=0)[right]  # (-1,-1) <- (1,-1) from y + 1
            else:                                               # custom hook: fall back unchanged
                self.f = cached(self.f, self._f_post, mask)     # generic (f, f_post, mask) boundary hook

    def run(self, n_steps):
        """Advance the simulation by n_steps time steps."""
        for _ in range(n_steps):
            self.step()

    def flow_observables(self):
        """Return (rho, u, max |u|, mean u_x); the scalar diagnostics exclude solid
        nodes (the union of all boundary masks), which carry non-physical populations."""
        self._ensure_bc_cache()                                # reuse the cached union mask (rebuild only on change)
        rho, u = macroscopic_observables(self.f)               # full fields, as before
        fluid = self._bc_cache[1]                              # cached fluid mask = ~union of all boundary masks
        speed = np.sqrt(np.sum(u * u, axis=0))               # speed field over the full grid
        return rho, u, float(np.max(speed[fluid])), float(np.mean(u[0][fluid]))
