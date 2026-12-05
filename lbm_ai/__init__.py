"""LBM_AI: pure-NumPy 2D D2Q9 lattice Boltzmann framework with a case-based CLI."""

from .core import (c, w, opp, equilibrium, collision_operator_BGK,
                   streaming_operator, macroscopic_observables)
from .boundaries import BCs_check_mask, BCs_no_slip, BCs_free_slip
from .simulation import Simulation

__version__ = "1.0.0"
