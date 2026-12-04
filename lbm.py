"""D2Q9 lattice constants and core LBM operators (pure NumPy)."""
import numpy as np

# D2Q9 discrete velocities: rest, cardinals, diagonals (dx = dt = 1).
c = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
              [1, 1], [-1, 1], [-1, -1], [1, -1]])
# Quadrature weights, c_s^2 = 1/3.
w = np.array([4.0 / 9.0] + [1.0 / 9.0] * 4 + [1.0 / 36.0] * 4)
# Opposite direction of each population.
opp = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])


def equilibrium(rho, u):
    """Second-order equilibrium: f_eq_i = w_i rho (1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u^2)."""
    cu = np.einsum('ij,j...->i...', c, u)
    usq = np.sum(u * u, axis=0)
    return w[:, None, None] * rho * (1.0 + 3.0 * cu + 4.5 * cu ** 2 - 1.5 * usq)


def collision_operator_BGK(f, tau, force=None):
    """BGK collision with optional body force: f <- f - (f - f_eq)/tau; nu = (tau - 0.5)/3.

    Forcing uses the shifted equilibrium velocity u_eq = u + tau*F/rho, which is
    first-order accurate in F and applied at every node, solid ones included.
    """
    rho, u = macroscopic_observables(f)
    if force is not None:
        u = u + tau * np.asarray(force, dtype=float) / rho
    return f - (f - equilibrium(rho, u)) / tau


def streaming_operator(f):
    """Stream each population along c_i with np.roll (periodic wrap-around)."""
    out = np.empty_like(f)
    for i in range(9):
        out[i] = np.roll(f[i], shift=(c[i, 1], c[i, 0]), axis=(0, 1))
    return out


def macroscopic_observables(f):
    """Macroscopic density and velocity: rho = sum f_i, u = sum f_i c_i / rho (u = 0 where rho = 0)."""
    rho = np.sum(f, axis=0)
    u = np.sum(f[:, None] * c[:, :, None, None], axis=0) / np.where(rho > 0.0, rho, 1.0)
    return rho, u
