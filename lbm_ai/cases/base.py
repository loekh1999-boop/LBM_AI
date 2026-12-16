import numpy as np  # array math for the Reynolds-number helper

from ..core import macroscopic_observables  # rho, u from populations
from dataclasses import dataclass


@dataclass
class CaseConfig:
    """Shared run-control fields every case Config inherits."""
    steps: int
    log_every: int
    outdir: str
    plot: bool = False

    def __post_init__(self):
        if not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError(f"steps must be a positive integer, got {self.steps!r}")
        if not isinstance(self.log_every, int) or self.log_every < 1:
            raise ValueError(f"log_every must be a positive integer, got {self.log_every!r}")
        if not isinstance(self.outdir, str) or not self.outdir:
            raise ValueError(f"outdir must be a non-empty string, got {self.outdir!r}")


def reynolds_number(sim, u_scale, length_scale):
    """Reynolds number of the current state, in lattice units, with nu = sim.nu.

    Any case can call it with its own scales: u_scale is the case's characteristic
    peak/mean speed, length_scale its characteristic length. Returns
    (Re_rms, Re_scale): the RMS-speed-based Re measured from the populations and
    the u_scale-based Re.
    """
    _, u = macroscopic_observables(sim.f)  # rho, u from the current populations
    u_rms = np.sqrt(np.mean(u[0] ** 2 + u[1] ** 2))  # measured RMS speed over the domain
    nu = sim.nu  # lattice viscosity nu = (tau - 0.5) / 3
    return u_rms * length_scale / nu, u_scale * length_scale / nu  # (Re_rms, Re_scale)
