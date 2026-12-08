"""Case: decaying 2D turbulence in a fully periodic box (no walls, no force). A band-limited random-phase velocity field seeds the inverse cascade: small vortices merge into larger coherent vortices. Goal: nice plots of turbulent flow, with a Kolmogorov-like energy spectrum."""

import os  # path joins for output filenames
from dataclasses import dataclass  # Config is a dataclass

import numpy as np  # FFT-based spectral initial condition

from ..core import macroscopic_observables  # rho, u from f
from ..simulation import Simulation  # sim object built in build()
from .base import CaseConfig  # shared run-control fields


@dataclass
class Config(CaseConfig):
    nx: int = 256
    ny: int = 256
    tau: float = 0.55               # nu = (tau-0.5)/3 = 0.0167; plain BGK needs tau >=~ 0.53
    rho: float = 1.0
    u0: float = 0.05                # peak speed; Mach ~ 0.087 < 0.1
    k_cut: float = 6.0              # seed eddies ~ nx/k_cut cells wide
    seed: int = 42                  # RNG seed for reproducible figures
    steps: int = 15000
    log_every: int = 750            # ~ one large-eddy turnover T ~ (nx/k_cut)/u0 ~ 850 steps
    snapshot_every: int = 750
    outdir: str = "outputs/turbulence_test"


def initial_velocity(nx, ny, u0, k_cut, seed):
    """Divergence-free band-limited random velocity from a Fourier streamfunction.

    Real white noise is band-limited in integer mode numbers and turned into a
    divergence-free field by taking the curl of the streamfunction in Fourier
    space, seeding many uncorrelated eddies of diameter ~ nx / k_cut cells.
    """
    rng = np.random.default_rng(seed)                      # fixed seed -> reproducible runs
    mx = np.fft.fftfreq(nx) * nx                           # integer mode numbers along x
    my = np.fft.fftfreq(ny) * ny                           # integer mode numbers along y
    m = np.hypot(my[:, None], mx[None, :])                 # |mode| grid, shape (ny, nx)
    psi_hat = np.fft.fft2(rng.standard_normal((ny, nx)))   # random-phase spectrum of real noise
    psi_hat *= np.exp(-(m / k_cut) ** 4)                   # band-limit energy to modes ~< k_cut
    psi_hat[0, 0] = 0.0                                    # remove the mean-flow mode
    kx = 2.0 * np.pi * np.fft.fftfreq(nx)                  # angular wavenumbers along x
    ky = 2.0 * np.pi * np.fft.fftfreq(ny)                  # angular wavenumbers along y
    kxg, kyg = np.meshgrid(kx, ky)                         # angular wavenumber grid
    u = np.empty((2, ny, nx))                               # velocity array, shape (2, ny, nx)
    u[0] = np.fft.ifft2(1j * kyg * psi_hat).real           # u_x = d(psi)/dy, exact in Fourier space
    u[1] = np.fft.ifft2(-1j * kxg * psi_hat).real          # u_y = -d(psi)/dx, exact in Fourier space
    return u * (u0 / np.abs(u).max())                      # rescale so the peak speed is u0

def vorticity(u):
    """Vorticity omega = du_y/dx - du_x/dy of a (2, ny, nx) velocity field, using
    periodic central differences (np.roll) so the periodic y wrap is exact."""
    du_y_dx = (np.roll(u[1], -1, axis=1) - np.roll(u[1], 1, axis=1)) / 2.0
    du_x_dy = (np.roll(u[0], -1, axis=0) - np.roll(u[0], 1, axis=0)) / 2.0
    return du_y_dx - du_x_dy


def build(cfg):
    """Build the fully periodic box initialized with a band-limited random velocity field."""
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho)
    sim.boundaries = []  # fully periodic: no boundary conditions
    sim.initialize(cfg.rho, initial_velocity(cfg.nx, cfg.ny, cfg.u0, cfg.k_cut, cfg.seed))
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
            plotting.save_heatmap(field, os.path.join(outdir, f"turb_{name}_{step}.png"),
                                  f"{label} at step {step}", label, cmap=cmap)
    plotting.save_history(history, ["ke", "enstrophy"],
                          os.path.join(outdir, "turb_energy.png"),
                          "Decaying 2D turbulence")
    print(f"saved 3 cell-colored field PNGs for each of {len(steps)} snapshots "
          f"(steps {', '.join(str(int(s)) for s in steps)}) and turb_energy.png in {outdir}")
