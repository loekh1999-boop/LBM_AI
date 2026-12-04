"""Demo: 2D channel Poiseuille flow (periodic in x, no-slip top/bottom, body force in x)."""
import argparse

import numpy as np

from lbm import macroscopic_observables
from simulation import Simulation

NX, NY, TAU, RHO = 64, 32, 0.5005, 1.0
F_X = 1e-5  # body force per node in x (nu = 0.1 -> u_max ~ 0.011 < 0.05)
N_STEPS = 50000


def run_demo():
    """Run the channel Poiseuille demo; return (sim, total mass at start)."""
    force = np.zeros((2, NY, NX))
    force[0] = F_X
    sim = Simulation(NX, NY, TAU, rho=RHO, force=force)
    sim.wall[0, :] = True   # no-slip bottom wall
    sim.wall[-1, :] = True  # no-slip top wall
    mass_start = float(macroscopic_observables(sim.f)[0].sum())
    sim.run(N_STEPS)
    return sim, mass_start


def save_plots(rho, u):
    """Save flow/density contour and velocity-profile PNGs (optional matplotlib dep)."""
    import matplotlib
    matplotlib.use("Agg")  # headless: save files instead of showing a window
    import matplotlib.pyplot as plt

    speed = np.sqrt(np.sum(u * u, axis=0))
    x, y = np.meshgrid(np.arange(NX), np.arange(NY))

    fig, ax = plt.subplots(figsize=(7, 3.5))
    cs = ax.contourf(x, y, speed, levels=20, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="|u|")
    ax.set(title="Velocity magnitude, full domain", xlabel="x", ylabel="y")
    fig.savefig("flow_contour.png", dpi=150, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    cs = ax.contourf(x, y, rho, levels=20, cmap="plasma")
    fig.colorbar(cs, ax=ax, label="rho")
    ax.set(title="Density, full domain", xlabel="x", ylabel="y")
    fig.savefig("density_contour.png", dpi=150, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(u[0, :, NX // 2], np.arange(NY), "o-")
    ax.set(title="Centerline velocity u_x(y)", xlabel="u_x", ylabel="y")
    ax.grid(True)
    fig.savefig("velocity_profile.png", dpi=150, bbox_inches="tight")

    print("saved flow_contour.png, density_contour.png, velocity_profile.png")


def main(plot=True):
    """Run the channel Poiseuille demo, print final stats, optionally save plots."""
    sim, mass_start = run_demo()
    rho, u, u_max, mean_ux = sim.flow_observables()
    mass_end = rho.sum()

    centerline = u[0, :, NX // 2]  # u_x profile along the channel centerline

    print(f"total mass start : {mass_start:.10f}")
    print(f"total mass end   : {mass_end:.10f}")
    print(f"mass drift       : {mass_end - mass_start:.3e}")
    print(f"viscosity nu     : {sim.nu:.6f} (from tau = {sim.tau})")
    print(f"max |u|          : {u_max:.6f}")
    print(f"mean u_x         : {mean_ux:.6f}")
    print(f"centerline u_x   : {centerline.max():.6f} (at y = {int(np.argmax(centerline))})")
    print("u_x profile along centerline (y : u_x):")
    for y in range(NY):
        print(f"  {y:2d} : {centerline[y]: .6f}")

    if plot:
        save_plots(rho, u)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true",
                        help="additionally save flow_contour.png, density_contour.png "
                             "and velocity_profile.png (requires matplotlib)")
    main(plot=parser.parse_args().plot)
