"""Default parameters for the Arctic sea-ice data analysis"""
import numpy as np

# Data
N_TIME_TOTAL = 310
N_TRAIN = 298  # 2001-01 .. 2025-10 (the v6 310-month analysis window)
N_TEST = 12    # 2025-11 .. 2026-10 (the twelve predicted months)

# Model
FAMILY = "bernoulli"
METHOD = "VEM"
J = 2
P = 2
D = 3
R_SMOOTH = 1

# Basis functions
NBASIS_FOURIER = 5
PERIOD = 12.0

# Penalty parameters: 5-fold leave-location-out CV winner on the v6 310-month cube
# (27-combination grid)
PENALTY = np.array([1.0, 10.0, 10000.0])

# CV
K_FOLD = 5

# CV grid of the penalty triple (lambda_mu, lambda_nu, lambda_pc)
# Taken from the original R script, sea_ice_data_analysis/MainEffects_seaice_data_analysis.R
# lines 127-131: grid_lambmus = c(1,100,10000), grid_lambmut = c(0.1,1,10),
# grid_lambpc = c(1,100,10000), expanded with expand.grid (first column varies fastest
# -> 27 combinations). Only the CV grid is defined here; the penalty used for the
# reported fit = (1, 10, 10000), the CV winner.
GRID_MUS = (1.0, 100.0, 10000.0)
GRID_MUT = (0.1, 1.0, 10.0)
GRID_PC = (1.0, 100.0, 10000.0)

# Forecasting
FORECAST_MONTHS = 12

__all__ = [
    "N_TIME_TOTAL", "N_TRAIN", "N_TEST",
    "FAMILY", "METHOD", "J", "P", "D", "R_SMOOTH",
    "NBASIS_FOURIER", "PERIOD",
    "PENALTY",
    "K_FOLD",
    "GRID_MUS", "GRID_MUT", "GRID_PC",
    "FORECAST_MONTHS",
]
