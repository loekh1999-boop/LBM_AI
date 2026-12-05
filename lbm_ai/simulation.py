"""Simulation driver: one step = collide -> apply boundaries -> stream."""
from typing import Callable

import numpy as np

from .core import collision_operator_BGK, equilibrium, macroscopic_observables, streaming_operator
from .boundaries import BCs_no_slip


class Simulation:
    """D2Q9 BGK simulation on an (nx, ny) grid; f has shape (9, ny, nx)."""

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
        # list of (mask, bc) pairs applied in order after collision; default no-slip on the wall mask
        self.boundaries: list[tuple[np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]] = [
            (self.wall, BCs_no_slip)
        ]
        self.f = equilibrium(self.rho, np.zeros((2, ny, nx)))

    @property
    def nu(self):
        """Kinematic viscosity nu = (tau - 0.5)/3."""
        return (self.tau - 0.5) / 3.0

    def initialize(self, rho, u):
        """Set f = equilibrium(rho, u); rho and u may be scalars or fields
        (u of shape (2, ny, nx))."""
        self.f = equilibrium(rho, u)

    def step(self):
        """One time step: BGK collide (with forcing), boundaries, stream."""
        f = collision_operator_BGK(self.f, self.tau, force=self.force)
        for mask, bc in self.boundaries:
            f = bc(f, mask)
        self.f = streaming_operator(f)

    def run(self, n_steps):
        """Advance the simulation by n_steps time steps."""
        for _ in range(n_steps):
            self.step()

    def flow_observables(self):
        """Return (rho, u, max |u|, mean u_x) of the current state."""
        rho, u = macroscopic_observables(self.f)
        speed = np.sqrt(np.sum(u * u, axis=0))
        return rho, u, float(np.max(speed)), float(np.mean(u[0]))
