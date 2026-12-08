"""Case: Experiment to create turbulence in a fully periodic box (no walls, no force). Goal: create nice plots of turbulent flow, with a Kolmogorov-like energy spectrum."""

import os
from dataclasses import dataclass

import numpy as np

from ..core import macroscopic_observables
from ..simulation import Simulation
from .base import CaseConfig


@dataclass
class Config(CaseConfig):
    nx: int = 128
    ny: int = 128
    tau: float = 0.501
    rho: float = 1.0
    u0: float = 0.05                # stream speed; Mach ~ 0.087 < 0.1
    delta: float | None = None      # optional block aspect scale
    amplitude: float | None = None  # vertical seed amplitude, default 0.01*u0
    steps: int = 10000
    log_every: int = 1000
    snapshot_every: int = 1000
    outdir: str = "outputs/turbulence_test"


def initial_velocity(nx, ny, u0, delta, amplitude):
    """Initialize a central stream block plus a periodic vertical seed.

    The central block sets u_x=u0 and a sinusoidal u_y perturbation seeds
    transverse motion.
    """
    x = np.arange(nx)[None, :]          # (1, nx)
    u = np.empty((2, ny, nx))

    u[0] = 0.0
    u[1] = 0.0
    if delta is None:
        delta = ny / 12.0
    if amplitude is None:
        amplitude = 0.01 * u0
    half_height = max(1, int(round(delta)))
    y0 = max(0, ny // 2 - half_height)
    y1 = min(ny, ny // 2 + half_height)
    x0 = max(0, nx // 3)
    x1 = min(nx, 2 * nx // 3)
    u[0, y0:y1, x0:x1] = u0
    u[1] = amplitude * np.sin(2.0 * np.pi * x / nx)
    return u

def vorticity(u):
    """Vorticity omega = du_y/dx - du_x/dy of a (2, ny, nx) velocity field, using
    periodic central differences (np.roll) so the periodic y wrap is exact."""
    du_y_dx = (np.roll(u[1], -1, axis=1) - np.roll(u[1], 1, axis=1)) / 2.0
    du_x_dy = (np.roll(u[0], -1, axis=0) - np.roll(u[0], 1, axis=0)) / 2.0
    return du_y_dx - du_x_dy


def build(cfg):
    """Build the fully periodic box initialized with a central stream and sine seed."""
    delta = cfg.delta if cfg.delta is not None else cfg.ny / 12.0
    amplitude = cfg.amplitude if cfg.amplitude is not None else 0.01 * cfg.u0
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho)
    sim.boundaries = []  # fully periodic: no boundary conditions
    sim.initialize(cfg.rho, initial_velocity(cfg.nx, cfg.ny, cfg.u0, delta, amplitude))
    return sim


def diagnostics(sim):
    """Mass, kinetic energy, enstrophy, max |u| and max |u_y| of the current state."""
    rho, u = macroscopic_observables(sim.f)
    speed = np.sqrt(np.sum(u * u, axis=0))
    omega = vorticity(u)
    return {
        "mass": float(rho.sum()),
        "ke": float(0.5 * np.sum(rho * speed ** 2)),
        "enstrophy": float(0.5 * np.sum(rho * omega ** 2)),
        "u_max": float(speed.max()),
        "uy_max": float(np.abs(u[1]).max()),
    }


def snapshot(sim):
    """Velocity and vorticity fields, captured by the runner at step 0, every
    cfg.snapshot_every steps, and the final step."""
    _, u = macroscopic_observables(sim.f)
    return {"velocity": u, "vorticity": vorticity(u)}


def finalize(sim, history, snapshots, cfg, outdir):
    """Save cell-colored vorticity/u_x/u_y PNGs plus the KE/enstrophy history plot."""
    from .. import plotting

    steps = snapshots["step"]
    for idx, step in enumerate(steps):
        for name, field, label, cmap in (
            ("vorticity", snapshots["vorticity"][idx], "omega", "RdBu_r"),
            ("velocity_x", snapshots["velocity"][idx][0], "u_x", "coolwarm"),
            ("velocity_y", snapshots["velocity"][idx][1], "u_y", "coolwarm"),
        ):
            plotting.save_heatmap(field, os.path.join(outdir, f"kh_{name}_{step}.png"),
                                  f"{label} at step {step}", label, cmap=cmap)
    plotting.save_history(history, ["ke", "enstrophy"],
                          os.path.join(outdir, "kh_energy.png"),
                          "Kelvin-Helmholtz growth")
    print(f"saved 3 cell-colored field PNGs for each of {len(steps)} snapshots "
          f"(steps {', '.join(str(int(s)) for s in steps)}) and kh_energy.png in {outdir}")
