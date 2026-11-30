"""Configuration of the flexible ILS used in the note (Table 2).

Parameters selected by iterated racing (irace). Only the first five values and
``restart_threshold`` affect the search: with ``restart_threshold=10`` the
stagnation counter never exceeds 9, so the perturbation strength
``1 + stagnant // strength_step`` is always 1 and ``strength_step`` and
``max_strength`` have no effect. They are kept so that runs reproduce the
published solutions exactly.
"""
from .enhanced_ils import ILSConfig

TUNED_CONFIG = ILSConfig(
    construction_noise=0.3864,     # epsilon_c
    insertion_noise=0.0708,        # epsilon_i
    temperature_factor=0.002785,   # tau
    cooling=0.9922,                # alpha
    depot_probability=0.1165,      # p_D
    strength_step=29,              # inactive (see above)
    max_strength=7,                # inactive (see above)
    restart_threshold=10,          # rho
    acceptance="sa",
    interroute_search=True,
)

ITERATIONS = 50
SEEDS = list(range(2026, 2056))   # 30 runs per instance
