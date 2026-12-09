"""Case: 2D channel Poiseuille flow (periodic in x, no-slip top/bottom, body force in x, initialized at the analytic profile)."""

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
    tau: float = 0.8          # nu = 0.1: the channel relaxes within ~2000 steps
    rho: float = 1.0
    force_x: float = 1e-5     # gives u_max ~ 0.0119 lattice units, Ma ~ 0.02 (low-Mach)
    steps: int = 5000         # ~5 relaxation times: fully converged with the parabola IC
    log_every: int = 500
    outdir: str = "outputs/poiseuille"


def build(cfg):
    """Build the forced channel, initialized at the analytic Poiseuille profile."""
    force = np.zeros((2, cfg.ny, cfg.nx))          # body force field, shape (2, ny, nx)
    force[0] = cfg.force_x                         # uniform body force in x
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho, force=force)  # f starts at rest
    sim.wall[0, :] = True                          # no-slip bottom wall
    sim.wall[-1, :] = True                         # no-slip top wall
    sim.boundaries = [(sim.wall, BCs_no_slip)]     # the default, set explicitly for clarity
    y = np.arange(cfg.ny)[:, None]                 # channel rows 0..ny-1 as a (ny, 1) column
    y_c = (cfg.ny - 1) / 2.0                       # center of the fluid band between the solid rows
    H_eff = cfg.ny - 2                             # wall planes half a lattice spacing outside the solid rows
    u_max = cfg.force_x * H_eff ** 2 / (8.0 * sim.nu)  # analytic centerline velocity for H_eff
    u0 = np.zeros((2, cfg.ny, cfg.nx))             # initial velocity field, shape (2, ny, nx)
    u0[0] = u_max * (1.0 - ((y - y_c) / (H_eff / 2.0)) ** 2)  # parabolic profile, zero at the wall planes
    sim.initialize(cfg.rho, u0)                    # f = equilibrium(rho, u0): start near steady state
    return sim


def diagnostics(sim):
    """Mass, max |u| and mean u_x of the current state."""
    rho, u, u_max, mean_ux = sim.flow_observables()
    return {"mass": float(rho.sum()), "u_max": u_max, "mean_ux": mean_ux}


def finalize(sim, history, snapshots, cfg, outdir):
    """Compare against the analytic centerline velocity and save field/profile PNGs;
    the profile is plotted over the fluid rows only (the solid wall rows carry
    non-physical populations, not fluid state)."""
    from .. import plotting

    rho, u, u_max, mean_ux = sim.flow_observables()
    H_eff = cfg.ny - 2                         # wall planes half a lattice spacing outside the solid rows
    u_analytic = cfg.force_x * H_eff ** 2 / (8.0 * sim.nu)  # analytic centerline velocity for H_eff
    print(f"analytic centerline u_max = F*H_eff^2/(8*nu) = {u_analytic:.6f} "
          f"(measured {u_max:.6f}, H_eff = {H_eff}, nu = {sim.nu:.6f})")
    speed = np.sqrt(np.sum(u * u, axis=0))
    plotting.save_heatmap(speed, os.path.join(outdir, "flow_contour.png"),
                          "Velocity magnitude, full domain", "|u|")
    plotting.save_heatmap(rho, os.path.join(outdir, "density_contour.png"),
                          "Density, full domain", "rho", cmap="plasma")
    y = np.arange(cfg.ny)                           # channel rows 0..ny-1 (same grid as the profile)
    y_c = (cfg.ny - 1) / 2.0                         # center of the fluid band between the solid rows
    u_analytic_y = u_analytic * (1.0 - ((y - y_c) / (H_eff / 2.0)) ** 2)  # analytic parabola from the constants only
    x_col = cfg.nx // 2                              # plotted column
    fluid_rows = ~sim.wall[:, x_col]                 # fluid rows in that column
    plotting.save_profile(np.arange(cfg.ny)[fluid_rows], u[0, :, x_col][fluid_rows],
                          os.path.join(outdir, "velocity_profile.png"),
                          "Centerline velocity u_x(y), fluid rows", "u_x", "y",
                          ref_x=u_analytic_y[fluid_rows], ref_label=f"analytic F*H_eff^2/(8*nu), H_eff = {H_eff}")  # overlay the analytic fit on the same rows
    print(f"saved flow_contour.png, density_contour.png, velocity_profile.png in {outdir}")
