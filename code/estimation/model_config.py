"""
Model configuration module
==========================
Defines the ModelConfig dataclass and the ExponentialFamily abstract class,
managing the parameters of the four Bernoulli/Poisson x LEM/VEM settings in one place.

Paper reference: Shen et al. (JASA)
"""

from dataclasses import dataclass, field
import numpy as np
from abc import ABC, abstractmethod


# ==============================================================================
# ExponentialFamily abstract base class
# ==============================================================================

class ExponentialFamily(ABC):
    """Abstract base class of an exponential-family distribution

    Paper Eq(1): p(Z|gamma) = h(Z) exp(Z*gamma - g(gamma))
    b'(x) = g'(x), b''(x) = g''(x)
    """

    @staticmethod
    @abstractmethod
    def b_prime(x: np.ndarray) -> np.ndarray:
        """First derivative b'(x)"""
        pass

    @staticmethod
    @abstractmethod
    def b_prime_prime(x: np.ndarray) -> np.ndarray:
        """Second derivative b''(x)"""
        pass

    @staticmethod
    @abstractmethod
    def init_gamma(z: np.ndarray) -> np.ndarray:
        """Initialise the gamma values"""
        pass

    @staticmethod
    @abstractmethod
    def compute_prob(gamma: np.ndarray) -> np.ndarray:
        """Compute the probabilities / intensities from gamma"""
        pass


class BernoulliFamily(ExponentialFamily):
    """Bernoulli distribution (logit link)

    b'(x) = exp(x)/(1+exp(x))  (sigmoid)
    b''(x) = exp(x)/(1+exp(x))^2
    """

    @staticmethod
    def b_prime(x: np.ndarray) -> np.ndarray:
        ex = np.exp(np.clip(x, -100, 100))
        return ex / (1.0 + ex)

    @staticmethod
    def b_prime_prime(x: np.ndarray) -> np.ndarray:
        ex = np.exp(np.clip(x, -100, 100))
        return ex / (1.0 + ex) ** 2

    @staticmethod
    def init_gamma(z: np.ndarray) -> np.ndarray:
        return np.log(19.0) * (2.0 * z - 1.0)

    @staticmethod
    def compute_prob(gamma: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(np.clip(-gamma, -100, 100)))


class PoissonFamily(ExponentialFamily):
    """Poisson distribution (log link)

    b'(x) = exp(x)
    b''(x) = exp(x)
    """

    @staticmethod
    def b_prime(x: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(x, -100, 100))

    @staticmethod
    def b_prime_prime(x: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(x, -100, 100))

    @staticmethod
    def init_gamma(z: np.ndarray) -> np.ndarray:
        return np.log(z + 1.0)

    @staticmethod
    def compute_prob(gamma: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(gamma, -100, 100))


# ==============================================================================
# Model configuration
# ==============================================================================

@dataclass
class ModelConfig:
    """sEFPC model configuration

    Collects every parameter, covering the Bernoulli/Poisson x LEM/VEM settings
    """

    # ---- Data settings ----
    family: str = "bernoulli"        # "bernoulli" | "poisson"
    method: str = "VEM"              # "VEM" | "LEM"
    n_time: int = 200                # number of time points T
    n_per_time: int = 600            # spatial observations per time point nt
    seed: int = 1                    # random seed

    # ---- Model structure ----
    J: int = 2                       # number of FPCs
    p: int = 2                       # AR order
    d: int = 3                       # degree of the Bernstein polynomials
    r: int = 1                       # smoothness order

    # ---- True parameters (for the simulation) ----
    varHJ1: float = 1.0              # innovation variance of FPC1
    varHJ2: float = 0.25             # innovation variance of FPC2
    sigma_noise: float = 1.0         # standard deviation of the noise
    K10: float = 0.8                 # AR(1) coefficient
    K20: float = 0.1                 # AR(2) coefficient

    # ---- Penalty parameters ----
    lambmus: float = 10.0            # penalty on the spatial main effect
    lambmut: float = 0.1             # penalty on the temporal main effect
    lambpc: float = 10.0             # penalty on the FPCs

    # ---- Basis settings ----
    nbasis_fourier: int = 11         # number of Fourier basis functions
    period: float = 12.0             # time period

    # ---- CV settings ----
    K_fold: int = 5                  # number of cross validation folds
    grid_mus: tuple = (0, 1, 10, 100, 1000)
    grid_mut: tuple = (0, 1, 10, 100)
    grid_pc: tuple = (0, 1, 10, 100, 1000)

    # ---- EM settings ----
    # The defaults match the reference implementation:
    #   Maxiter = 100, outer EM convergence tolerance = 0.005 (the criterion only involves the relative change of thetab/thetac).
    # They used to be 50/1e-4 -- the reference converges in a median of about 46 iterations, but the looser 0.005 tolerance is
    # what produced the paper numbers (tol=1e-4 iterates more and drifts along the variance-absorption direction).
    max_iter_em: int = 100           # EM maximum number of iterations (reference: 100)
    tol_em: float = 0.005            # EM convergence tolerance (reference: criteria > 0.005)
    max_iter_init: int = 100         # maximum iterations of the initialisation (reference: 100)

    # ---- Parallel settings ----
    n_cores: int = 1                 # number of parallel cores
    n_simu: int = 100                # number of simulation replicates

    # ---- Result storage ----
    results_dir: str = "results"     # result directory

    @property
    def exp_family(self) -> ExponentialFamily:
        """Return the exponential-family instance"""
        if self.family == "bernoulli":
            return BernoulliFamily()
        else:
            return PoissonFamily()

    @classmethod
    def from_cli(cls, **kwargs):
        """Create a configuration from the command line arguments"""
        defaults = {
            'family': 'bernoulli',
            'method': 'VEM',
            'n_time': 200,
            'n_per_time': 600,
            'seed': 1,
            'n_cores': 1,
            'n_simu': 100,
        }
        defaults.update(kwargs)
        return cls(**defaults)
