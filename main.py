"""Demo: 2D channel Poiseuille flow (periodic in x, no-slip top/bottom, body force in x)."""
import numpy as np

from lbm import macros
from simulation import Simulation

nx, ny, tau = 64, 32, 0.8
f_x = 1e-5  # body force per node in x (nu = 0.1 -> u_max ~ 0.011 < 0.05)
n_steps = 5000

force = np.zeros((2, ny, nx))
force[0] = f_x

sim = Simulation(nx, ny, tau, force=force)
sim.wall[0, :] = True   # no-slip bottom wall
sim.wall[-1, :] = True  # no-slip top wall

mass_start = macros(sim.f)[0].sum()
sim.run(n_steps)
rho, u, u_max, mean_ux = sim.stats()
mass_end = rho.sum()

centerline = u[0, :, nx // 2]  # u_x profile along the channel centerline

print(f"total mass start : {mass_start:.10f}")
print(f"total mass end   : {mass_end:.10f}")
print(f"mass drift       : {mass_end - mass_start:.3e}")
print(f"max |u|          : {u_max:.6f}")
print(f"mean u_x         : {mean_ux:.6f}")
print(f"centerline u_x   : {centerline.max():.6f} (at y = {int(np.argmax(centerline))})")
print("u_x profile along centerline (y : u_x):")
for y in range(ny):
    print(f"  {y:2d} : {centerline[y]: .6f}")
