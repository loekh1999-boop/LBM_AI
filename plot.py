"""Optional visualization of the Poiseuille demo (needs matplotlib, not a core dep).

Saves flow_contour.png (velocity magnitude over the full domain),
density_contour.png (rho) and velocity_profile.png (centerline u_x).
"""
import matplotlib
matplotlib.use("Agg")  # headless: save files instead of showing a window
import matplotlib.pyplot as plt
import numpy as np

from main import F_X, N_STEPS, NX, NY, TAU
from simulation import Simulation


def run_demo():
    """Run the same channel demo as main.py and return (rho, u)."""
    force = np.zeros((2, NY, NX))
    force[0] = F_X
    sim = Simulation(NX, NY, TAU, force=force)
    sim.wall[0, :] = True
    sim.wall[-1, :] = True
    sim.run(N_STEPS)
    rho, u, _, _ = sim.flow_observables()
    return rho, u

def main():
    """Plot velocity contour, density contour, and the centerline velocity line."""
    rho, u = run_demo()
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

if __name__ == "__main__":
    main()