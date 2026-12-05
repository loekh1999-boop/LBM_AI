"""Case: 2D channel Poiseuille flow (periodic in x, no-slip top/bottom, body force in x)."""

import os
from dataclasses import dataclass

import numpy as np

from ..boundaries import BCs_no_slip
from ..simulation import Simulation
from .base import CaseConfig


@dataclass
class Config(CaseConfig):
    nx: int = 64
    ny: int = 32
    tau: float = 0.5005
    rho: float = 1.0
    force_x: float = 1e-5  # body force per node in x
    steps: int = 50000
    log_every: int = 5000
    outdir: str = "outputs/poiseuille"


def build(cfg):
    """Build the forced channel: no-slip walls at y=0 and y=ny-1, body force F_x."""
    force = np.zeros((2, cfg.ny, cfg.nx))
    force[0] = cfg.force_x
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho, force=force)
    sim.wall[0, :] = True   # no-slip bottom wall
    sim.wall[-1, :] = True  # no-slip top wall
    sim.boundaries = [(sim.wall, BCs_no_slip)]  # the default, set explicitly for clarity
    return sim


def diagnostics(sim):
    """Mass, max |u| and mean u_x of the current state."""
    rho, u, u_max, mean_ux = sim.flow_observables()
    return {"mass": float(rho.sum()), "u_max": u_max, "mean_ux": mean_ux}


def finalize(sim, history, snapshots, cfg, outdir):
    """Compare against the analytic centerline velocity and save contour/profile PNGs."""
    from .. import plotting

    rho, u, u_max, mean_ux = sim.flow_observables()
    H = cfg.ny  # half-way bounce-back: walls at y = -0.5 and y = ny - 0.5, so H = ny
    u_analytic = cfg.force_x * H ** 2 / (8.0 * sim.nu)
    print(f"analytic centerline u_max = F*H^2/(8*nu) = {u_analytic:.6f} "
          f"(measured {u_max:.6f}, H = {H}, nu = {sim.nu:.6f})")
    speed = np.sqrt(np.sum(u * u, axis=0))
    plotting.save_contour(speed, os.path.join(outdir, "flow_contour.png"),
                          "Velocity magnitude, full domain", "|u|")
    plotting.save_contour(rho, os.path.join(outdir, "density_contour.png"),
                          "Density, full domain", "rho", cmap="plasma")
    plotting.save_profile(np.arange(cfg.ny), u[0, :, cfg.nx // 2],
                          os.path.join(outdir, "velocity_profile.png"),
                          "Centerline velocity u_x(y)", "u_x", "y")
    print(f"saved flow_contour.png, density_contour.png, velocity_profile.png in {outdir}")
