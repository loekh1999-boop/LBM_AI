"""Case: 2D Kelvin-Helmholtz instability in a fully periodic box (no walls, no force)."""

from dataclasses import dataclass

import numpy as np

from ..lbm import equilibrium, macroscopic_observables
from ..simulation import Simulation
from .base import CaseConfig


@dataclass
class Config(CaseConfig):
    nx: int = 128
    ny: int = 128
    tau: float = 0.6
    rho: float = 1.0
    u0: float = 0.05            # stream speed; Mach ~ 0.087 < 0.1
    delta: float | None = None      # shear-layer thickness, default ny/12
    amplitude: float | None = None  # seed amplitude, default 0.01*u0
    steps: int = 10000
    log_every: int = 500
    plot_every: int = 1000
    outdir: str = "outputs/kelvin_helmholtz"


def initial_velocity(nx, ny, u0, delta, amplitude):
    """Counter-flowing streams u_x(y) = u0 tanh((y - ny/2)/delta) plus seed u_y(x) = amplitude sin(2 pi x / nx).

    Returns u of shape (2, ny, nx). Periodicity in y creates the second shear layer
    across the y = 0/ny wrap, the standard periodic Kelvin-Helmholtz setup.
    """
    y = np.arange(ny)[:, None]          # (ny, 1)
    x = np.arange(nx)[None, :]          # (1, nx)
    u = np.empty((2, ny, nx))
    u[0] = u0 * np.tanh((y - ny / 2.0) / delta)
    u[1] = amplitude * np.sin(2.0 * np.pi * x / nx)
    return u


def vorticity(u):
    """Vorticity omega = du_y/dx - du_x/dy of a (2, ny, nx) velocity field."""
    return np.gradient(u[1], axis=1) - np.gradient(u[0], axis=0)


def diagnostics(sim):
    """Return (mass, kinetic energy, enstrophy, max |u|, max |u_y|) of the current state."""
    rho, u = macroscopic_observables(sim.f)
    speed = np.sqrt(np.sum(u * u, axis=0))
    omega = vorticity(u)
    mass = float(rho.sum())
    ke = float(0.5 * np.sum(rho * speed ** 2))
    enstrophy = float(0.5 * np.sum(rho * omega ** 2))
    return mass, ke, enstrophy, float(speed.max()), float(np.abs(u[1]).max())


def run_case(nx=128, ny=128, tau=0.6, u0=0.05, delta=None, amplitude=None,
             steps=10000, log_every=500, rho=1.0, plot_every=1000):
    """Run the periodic Kelvin-Helmholtz case; return (sim, history).

    history contains diagnostic values at log/plot steps and velocity/vorticity
    snapshots at step 0, every plot_every steps, and the final step.
    """
    if not isinstance(plot_every, (int, np.integer)) or plot_every <= 0:
        raise ValueError(f"plot_every must be a positive integer, got {plot_every}")
    if delta is None:
        delta = ny / 12.0
    if amplitude is None:
        amplitude = 0.01 * u0
    sim = Simulation(nx, ny, tau, rho=rho)
    sim.f = equilibrium(rho, initial_velocity(nx, ny, u0, delta, amplitude))

    history = {"step": [], "mass": [], "ke": [], "enstrophy": [],
               "u_max": [], "uy_max": [], "plot_step": [],
               "velocity": [], "vorticity": []}

    def record(step):
        mass, ke, enstrophy, u_max, uy_max = diagnostics(sim)
        _, u = macroscopic_observables(sim.f)
        history["step"].append(step)
        history["mass"].append(mass)
        history["ke"].append(ke)
        history["enstrophy"].append(enstrophy)
        history["u_max"].append(u_max)
        history["uy_max"].append(uy_max)
        if step == 0 or step % plot_every == 0 or step == steps:
            history["plot_step"].append(step)
            history["velocity"].append(u.copy())
            history["vorticity"].append(vorticity(u))
        print(f"step {step:6d} : mass {mass:.10f}  KE {ke:.6e}  enstrophy {enstrophy:.6e}  "
              f"max|u| {u_max:.6f}  max|u_y| {uy_max:.6e}")

    print(f"Kelvin-Helmholtz: nx={nx} ny={ny} tau={tau} nu={sim.nu:.6f} u0={u0} "
          f"delta={delta:.3f} amplitude={amplitude:.3e} steps={steps}")
    record(0)
    for step in range(1, steps + 1):
        sim.step()
        if step % log_every == 0 or step % plot_every == 0 or step == steps:
            record(step)
    return sim, history


def main(cfg):
    """Run the Kelvin-Helmholtz case from a Config and print the summary."""
    sim, history = run_case(nx=cfg.nx, ny=cfg.ny, tau=cfg.tau, u0=cfg.u0,
                            delta=cfg.delta, amplitude=cfg.amplitude,
                            steps=cfg.steps, log_every=cfg.log_every,
                            rho=cfg.rho, plot_every=cfg.plot_every)
    mass0, mass1 = history["mass"][0], history["mass"][-1]
    print(f"total mass start : {mass0:.10f}")
    print(f"total mass end   : {mass1:.10f}")
    print(f"mass drift       : {mass1 - mass0:.3e}")
    print(f"viscosity nu     : {sim.nu:.6f} (from tau = {sim.tau})")
    print(f"max |u|          : {history['u_max'][-1]:.6f} (< 0.1 low-Mach check)")
    print(f"max |u_y| start  : {history['uy_max'][0]:.6e}")
    print(f"max |u_y| end    : {history['uy_max'][-1]:.6e} "
          f"(growth factor {history['uy_max'][-1] / history['uy_max'][0]:.1f}x)")
    if cfg.plot:
        print("plot output is wired up with the shared runner in a follow-up commit")
