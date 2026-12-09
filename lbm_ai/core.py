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
    """BGK collision f <- f - (f - f_eq)/tau, with optional force via shifted u_eq = u + tau*F/rho."""
    rho, u = macroscopic_observables(f)
    if force is not None:
        u = u + tau * np.asarray(force, dtype=float) / rho
    return f - (f - equilibrium(rho, u)) / tau


def streaming_operator(f):
    """Stream each population along c_i with np.roll (periodic wrap-around)."""
    out = np.empty_like(f)                                   # fresh output array, one per call
    for i in range(9):                                        # per population (reference implementation)
        out[i] = np.roll(f[i], shift=(c[i, 1], c[i, 0]), axis=(0, 1))  # periodic shift
    return out


def _roll_into(dst, src, sy, sx):
    """Write np.roll(src, (sy, sx)) into dst in place: dst[y, x] = src[(y - sy) % H, (x - sx) % W]."""
    H, W = src.shape                                          # spatial shape (ny, nx)
    sy %= H                                                   # normalize the y shift into [0, H)
    sx %= W                                                   # normalize the x shift into [0, W)
    dst[sy:H, sx:W] = src[0:H - sy, 0:W - sx]                 # block A: interior (both shifts forward)
    dst[sy:H, 0:sx] = src[0:H - sy, W - sx:W]                 # block B: x wrapped around
    dst[0:sy, sx:W] = src[H - sy:H, 0:W - sx]                 # block C: y wrapped around
    dst[0:sy, 0:sx] = src[H - sy:H, W - sx:W]                 # block D: both wrapped around


def macroscopic_observables(f):
    """Macroscopic density and velocity: rho = sum f_i, u = sum f_i c_i / rho (u = 0 where rho = 0)."""
    rho = np.sum(f, axis=0)                                   # density = zeroth moment
    ux = (f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7])          # x moment = sum f_i c_ix, no (9,2,ny,nx) temp
    uy = (f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8])          # y moment = sum f_i c_iy, no (9,2,ny,nx) temp
    u = np.zeros((2,) + f.shape[1:])                          # velocity container, zero where rho = 0
    np.divide(ux, rho, out=u[0], where=rho > 0.0)             # u_x = moment/rho (keeps 0 where rho = 0)
    np.divide(uy, rho, out=u[1], where=rho > 0.0)             # u_y = moment/rho, zero where rho = 0
    return rho, u
