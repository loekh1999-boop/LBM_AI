"""Case: 2D channel Poiseuille flow (periodic in x, no-slip top/bottom, body force in x)."""

from dataclasses import dataclass

import numpy as np

from ..lbm import macroscopic_observables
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
    return sim


def main(cfg):
    """Run the channel Poiseuille case from a Config and print progress/stats."""
    sim = build(cfg)
    mass_start = float(macroscopic_observables(sim.f)[0].sum())
    for step in range(1, cfg.steps + 1):
        sim.step()
        if step % cfg.log_every == 0 or step == cfg.steps:
            rho, u, u_max, mean_ux = sim.flow_observables()
            print(f"step {step:6d} : mass {rho.sum():.10f}  max|u| {u_max:.6f}  "
                  f"mean u_x {mean_ux:.6f}")
    rho, u, u_max, mean_ux = sim.flow_observables()
    print(f"total mass start : {mass_start:.10f}")
    print(f"total mass end   : {rho.sum():.10f}")
    print(f"viscosity nu     : {sim.nu:.6f} (from tau = {sim.tau})")
    print(f"max |u|          : {u_max:.6f}")
    print(f"mean u_x         : {mean_ux:.6f}")
    if cfg.plot:
        print("plot output is wired up with the shared runner in a follow-up commit")
