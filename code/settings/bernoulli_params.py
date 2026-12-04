"""Default parameters for the Bernoulli simulation"""
import numpy as np

# Parallel settings
NCORES = 15
NSIMU = 100

# Simulation factors
N_TIME = 200
NT_VALUES = [300, 400, 500, 600]

# True (data-generating) parameters
VAR_HJ1 = 1.0
VAR_HJ2 = 0.25
SIGMA_NOISE = 1.0
K10 = 0.8
K20 = 0.1

# Model structure
J = 2
P = 2
D = 3
R_SMOOTH = 1

# Basis functions
NBASIS_FOURIER = 11
PERIOD = 12.0

# Optimal penalty parameters (the preset optimum)
OPTIMAL_PENALTY_VEM = np.array([10.0, 0.1, 10.0])
OPTIMAL_PENALTY_LEM = np.array([10.0, 0.1, 10.0])

# CV search grid
GRID_MUS_VEM = np.array([0, 1, 10, 100, 1000])
GRID_MUT_VEM = np.array([0, 1, 10, 100])
GRID_PC_VEM = np.array([0, 1, 10, 100, 1000])

GRID_MUS_LEM = np.array([0, 1, 10, 100, 1000])
GRID_MUT_LEM = np.array([0, 0.1, 1, 10])
GRID_PC_LEM = np.array([0, 1, 10, 100, 1000])
