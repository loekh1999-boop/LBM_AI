"""Simulation driver: one step = collide -> apply boundaries -> stream."""
import numpy as np

from lbm import equilibrium, macros, stream
from boundaries import apply_periodic, apply_no_slip


class Simulation:
    """D2Q9 BGK simulation on an (nx, ny) grid; f has shape (9, ny, nx)."""

    def __init__(self, nx, ny, tau, force=None):
        """Init with rho = 1 at rest; force is an optional (2, ny, nx) body force."""
        self.nx, self.ny, self.tau = nx, ny, tau
        self.force = np.zeros((2, ny, nx)) if force is None else np.asarray(force, float)
        self.wall = np.zeros((ny, nx), dtype=bool)
        self.boundary = apply_no_slip
        self.f = equilibrium(np.ones((ny, nx)), np.zeros((2, ny, nx)))
        self.f_post = self.f.copy()

    def step(self):
        """One time step: BGK collide (with forcing), boundaries, stream."""
        rho, u = macros(self.f)
        u_eq = u + self.tau * self.force / rho
        feq = equilibrium(rho, u_eq)
        self.f_post = self.f - (self.f - feq) / self.tau
        self.f_post = apply_periodic(self.f_post)
        self.f_post = self.boundary(self.f_post, self.wall)
        self.f = stream(self.f_post)

    def run(self, n_steps):
        """Advance the simulation by n_steps time steps."""
        for _ in range(n_steps):
            self.step()

    def stats(self):
        """Return (rho, u, max |u|, mean u_x) of the current state."""
        rho, u = macros(self.f)
        speed = np.sqrt(np.sum(u * u, axis=0))
        return rho, u, float(np.max(speed)), float(np.mean(u[0]))
