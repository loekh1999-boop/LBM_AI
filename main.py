"""Demo: 2D channel Poiseuille flow (periodic in x, no-slip top/bottom, body force in x)."""
import numpy as np

from lbm import macroscopic_observables
from simulation import Simulation

NX, NY, TAU = 64, 32, 0.8
F_X = 1e-5  # body force per node in x (nu = 0.1 -> u_max ~ 0.011 < 0.05)
N_STEPS = 5000


def main():
    """Run the channel Poiseuille demo and print final stats."""
    force = np.zeros((2, NY, NX))
    force[0] = F_X

    sim = Simulation(NX, NY, TAU, force=force)
    sim.wall[0, :] = True   # no-slip bottom wall
    sim.wall[-1, :] = True  # no-slip top wall

    mass_start = macroscopic_observables(sim.f)[0].sum()
    sim.run(N_STEPS)
    rho, u, u_max, mean_ux = sim.flow_observables()
    mass_end = rho.sum()

    centerline = u[0, :, NX // 2]  # u_x profile along the channel centerline

    print(f"total mass start : {mass_start:.10f}")
    print(f"total mass end   : {mass_end:.10f}")
    print(f"mass drift       : {mass_end - mass_start:.3e}")
    print(f"max |u|          : {u_max:.6f}")
    print(f"mean u_x         : {mean_ux:.6f}")
    print(f"centerline u_x   : {centerline.max():.6f} (at y = {int(np.argmax(centerline))})")
    print("u_x profile along centerline (y : u_x):")
    for y in range(NY):
        print(f"  {y:2d} : {centerline[y]: .6f}")

if __name__ == "__main__":
    main()