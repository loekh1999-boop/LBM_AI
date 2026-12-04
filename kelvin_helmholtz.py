"""Demo: 2D Kelvin-Helmholtz instability in a fully periodic box (no walls, no force)."""
import argparse

import numpy as np

from lbm import equilibrium, macroscopic_observables
from simulation import Simulation

NX, NY, TAU, RHO = 128, 128, 0.6, 1.0
U0 = 0.05           # stream speed; Mach ~ 0.087 < 0.1
N_STEPS, LOG_EVERY = 10000, 500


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


def run_case(nx=NX, ny=NY, tau=TAU, u0=U0, delta=None, amplitude=None,
             steps=N_STEPS, log_every=LOG_EVERY, rho=RHO):
    """Run the periodic Kelvin-Helmholtz case; return (sim, history).

    history is a dict of lists (step, mass, ke, enstrophy, u_max, uy_max) plus
    vorticity snapshots (vort_step, vorticity) recorded every log_every steps.
    """
    if delta is None:
        delta = ny / 25.0
    if amplitude is None:
        amplitude = 0.01 * u0
    sim = Simulation(nx, ny, tau, rho=rho)
    sim.f = equilibrium(rho, initial_velocity(nx, ny, u0, delta, amplitude))

    history = {"step": [], "mass": [], "ke": [], "enstrophy": [],
               "u_max": [], "uy_max": [], "vort_step": [], "vorticity": []}

    def record(step):
        mass, ke, enstrophy, u_max, uy_max = diagnostics(sim)
        _, u = macroscopic_observables(sim.f)
        history["step"].append(step)
        history["mass"].append(mass)
        history["ke"].append(ke)
        history["enstrophy"].append(enstrophy)
        history["u_max"].append(u_max)
        history["uy_max"].append(uy_max)
        history["vort_step"].append(step)
        history["vorticity"].append(vorticity(u))
        print(f"step {step:6d} : mass {mass:.10f}  KE {ke:.6e}  enstrophy {enstrophy:.6e}  "
              f"max|u| {u_max:.6f}  max|u_y| {uy_max:.6e}")

    print(f"Kelvin-Helmholtz: nx={nx} ny={ny} tau={tau} nu={sim.nu:.6f} u0={u0} "
          f"delta={delta:.3f} amplitude={amplitude:.3e} steps={steps}")
    print(f"{'step':>6s} : {'mass':>14s}  {'KE':>10s}  {'enstrophy':>10s}  "
          f"{'max|u|':>8s}  {'max|u_y|':>10s}")
    record(0)
    for step in range(1, steps + 1):
        sim.step()
        if step % log_every == 0 or step == steps:
            record(step)
    return sim, history


def save_plots(history):
    """Save vorticity snapshots (start/mid/end) and a KE/enstrophy time series (optional matplotlib dep)."""
    import matplotlib
    matplotlib.use("Agg")  # headless: save files instead of showing a window
    import matplotlib.pyplot as plt

    ny, nx = history["vorticity"][0].shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny))
    names = ["kh_vorticity_start.png", "kh_vorticity_mid.png", "kh_vorticity_end.png"]
    picks = [0, len(history["vorticity"]) // 2, -1]
    for name, idx in zip(names, picks):
        omega = history["vorticity"][idx]
        step = history["vort_step"][idx]
        fig, ax = plt.subplots(figsize=(6, 5))
        cs = ax.contourf(x, y, omega, levels=20, cmap="RdBu_r")
        fig.colorbar(cs, ax=ax, label="omega")
        ax.set(title=f"Vorticity at step {step}", xlabel="x", ylabel="y")
        fig.savefig(name, dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    steps = np.array(history["step"])
    ax.plot(steps, history["ke"], label="kinetic energy")
    ax.plot(steps, history["enstrophy"], label="enstrophy")
    ax.set(title="Kelvin-Helmholtz growth", xlabel="step", ylabel="")
    ax.legend()
    ax.grid(True)
    fig.savefig("kh_energy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"saved {', '.join(names)}, kh_energy.png")


def main(nx=NX, ny=NY, tau=TAU, u0=U0, delta=None, amplitude=None,
         steps=N_STEPS, log_every=LOG_EVERY, plot=False):
    """Run the Kelvin-Helmholtz case, print final stats, optionally save plots."""
    sim, history = run_case(nx=nx, ny=ny, tau=tau, u0=u0, delta=delta,
                            amplitude=amplitude, steps=steps, log_every=log_every)
    mass0, mass1 = history["mass"][0], history["mass"][-1]
    print(f"total mass start : {mass0:.10f}")
    print(f"total mass end   : {mass1:.10f}")
    print(f"mass drift       : {mass1 - mass0:.3e}")
    print(f"viscosity nu     : {sim.nu:.6f} (from tau = {sim.tau})")
    print(f"max |u|          : {history['u_max'][-1]:.6f} (< 0.1 low-Mach check)")
    print(f"max |u_y| start  : {history['uy_max'][0]:.6e}")
    print(f"max |u_y| end    : {history['uy_max'][-1]:.6e} "
          f"(growth factor {history['uy_max'][-1] / history['uy_max'][0]:.1f}x)")
    if plot:
        save_plots(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=NX, help="grid size in x")
    parser.add_argument("--ny", type=int, default=NY, help="grid size in y")
    parser.add_argument("--tau", type=float, default=TAU, help="relaxation time (> 0.5)")
    parser.add_argument("--u0", type=float, default=U0, help="stream speed (keep Mach < 0.1)")
    parser.add_argument("--delta", type=float, default=None,
                        help="shear-layer thickness (default ny/25)")
    parser.add_argument("--amplitude", type=float, default=None,
                        help="seed perturbation amplitude (default 0.01*u0)")
    parser.add_argument("--steps", type=int, default=N_STEPS, help="number of time steps")
    parser.add_argument("--log-every", type=int, default=LOG_EVERY,
                        help="record and print diagnostics every N steps")
    parser.add_argument("--plot", action="store_true",
                        help="additionally save kh_vorticity_{start,mid,end}.png and "
                             "kh_energy.png (requires matplotlib)")
    args = parser.parse_args()
    main(nx=args.nx, ny=args.ny, tau=args.tau, u0=args.u0, delta=args.delta,
         amplitude=args.amplitude, steps=args.steps, log_every=args.log_every,
         plot=args.plot)
