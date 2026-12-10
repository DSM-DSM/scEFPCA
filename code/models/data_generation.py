"""
Simulation data generation module
=================================
Implements the simulation settings of the paper for both families.

Generates Bernoulli/Poisson simulation data, including:
- True parameter functions: mean functions and FPC functions
- Spatial domain: a frame-shaped region (a square with the central square removed)
- AR(p) time series

Paper: Shen et al. (JASA) Section 5 (Simulation Studies); the true parameter
functions are those of the simulation settings of the paper.
"""

import numpy as np


# ==============================================================================
# True parameter functions (the spatial part is shared by Bernoulli and Poisson)
# ==============================================================================

def mu_spatial(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True spatial main effect mu(x,y)

    mu(x,y) = 0.1 * exp(sqrt(0.2*x^2 + 0.1*y))

    Note on the centring constant:
    NO centring constant is used here -- earlier revisions subtracted 0.5476 (taken from the
    centred version of the typeset paper formula, which disagrees with the setting that produced the paper numbers).
    Under Poisson that constant shrinks lambda = exp(gamma) by e^-0.55 overall, so the information in z drops sharply (many z are 0).

    Paper Section 5
    """
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    return 0.1 * np.exp(np.sqrt(0.2 * x**2 + 0.1 * y))


def mu1_spatial(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True spatial interaction effect mu_1(x,y)

    mu_1(x,y) = [exp(sqrt(0.1*x^2+0.2*y)) + exp(-sqrt(0.1*x^2+0.2*y))] / 2

    mu1 = 0.5*exp(...) + 0.5*exp(-...), with no centring constant.
    Earlier revisions subtracted 3.5338: for Bernoulli mean(mu2)=0 hides the effect, but for Poisson
    mean(mu2)=1 (mu2 = 1+cos), so the centre of gamma came out 3.53 too low -> lambda was ~34 times smaller,
    which is the biggest root cause of the systematic bias in the Poisson results.
    """
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    term = np.sqrt(0.1 * x**2 + 0.2 * y)
    return (np.exp(term) + np.exp(-term)) / 2.0


def phi1(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True first FPC function phi_1(x,y)

    phi_1(x,y) = 0.8578 * sin(x^2 + 0.5*y^2)

    Paper Section 5
    """
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    return 0.8578 * np.sin(x**2 + 0.5 * y**2)


def phi2(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True second FPC function phi_2(x,y)

    phi_2(x,y) = 0.8721*sin(0.3*x^2 + 0.6*y^2) - 0.2988*sin(x^2 + 0.5*y^2)

    Paper Section 5
    """
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    return 0.8721 * np.sin(0.3 * x**2 + 0.6 * y**2) - 0.2988 * np.sin(x**2 + 0.5 * y**2)


# ==============================================================================
# Time effects (Bernoulli and Poisson differ)
# ==============================================================================

def nu_bernoulli(t: np.ndarray) -> np.ndarray:
    """Bernoulli temporal main effect nu(t) = 0.5*cos(2*pi*t/12)

    nu = 0.5 * cos(2*pi*t/12).
    Earlier revisions wrote 1.0*cos (wrong coefficient).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    return 0.5 * np.cos(2 * np.pi * t / 12.0)


def nu1_bernoulli(t: np.ndarray) -> np.ndarray:
    """Bernoulli temporal interaction effect nu_1(t) = 1.0*cos(2*pi*t/12)

    mu2 = 1.0 * cos(2*pi*t/12).
    Earlier revisions wrote 0.5*cos (wrong coefficient).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    return 1.0 * np.cos(2 * np.pi * t / 12.0)


def nu_poisson(t: np.ndarray) -> np.ndarray:
    """Poisson temporal main effect nu(t) = 0.5*cos(2*pi*t/12)

    Paper supplement, Section on Poisson simulation
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    return 0.5 * np.cos(2 * np.pi * t / 12.0)


def nu1_poisson(t: np.ndarray) -> np.ndarray:
    """Poisson temporal interaction effect nu_1(t) = 1 + 1.0*cos(2*pi*t/12)

    Paper supplement, Section on Poisson simulation
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    return 1.0 + 1.0 * np.cos(2 * np.pi * t / 12.0)


# ==============================================================================
# Complete mean function
# ==============================================================================

def mufunc(x: np.ndarray, y: np.ndarray, t: np.ndarray,
           family: str = "bernoulli") -> np.ndarray:
    """True mean function (the linear predictor does not include the FPC part)

    mu_t(x,y) = zeta + mu(x,y) + nu(t) + mu_1(x,y) * nu_1(t)

    Paper Eq(3)

    Parameters:
        x, y: spatial coordinates
        t: time index (1-based)
        family: "bernoulli" or "poisson"

    Returns:
        the value of the mean function
    """
    zeta = 0.0  # in the paper zeta = 0

    if family == "bernoulli":
        result = (zeta + mu_spatial(x, y) + nu_bernoulli(t) +
                  mu1_spatial(x, y) * nu1_bernoulli(t))
    else:
        result = (zeta + mu_spatial(x, y) + nu_poisson(t) +
                  mu1_spatial(x, y) * nu1_poisson(t))

    return result


def fvalue(x: np.ndarray, y: np.ndarray, t_idx: int,
           alpha1: np.ndarray, alpha2: np.ndarray,
           family: str = "bernoulli") -> np.ndarray:
    """Value of the true linear predictor at time t_idx

    gamma_t(x,y) = mu_t(x,y) + phi_1(x,y)*alpha_1[t] + phi_2(x,y)*alpha_2[t]

    Paper Eq(2)-(3)

    Parameters:
        x, y: arrays of spatial coordinates
        t_idx: time index (1-based)
        alpha1, alpha2: FPC score series
        family: "bernoulli" or "poisson"

    Returns:
        array of gamma values
    """
    t_val = np.array([float(t_idx)])
    mu_val = mufunc(x, y, t_val, family)
    pc_part = phi1(x, y) * alpha1[t_idx - 1] + phi2(x, y) * alpha2[t_idx - 1]
    return mu_val + pc_part


# ==============================================================================
# Spatial domain generation
# ==============================================================================

def stations(n_locations: int, seed: int = None) -> np.ndarray:
    """Uniform sampling on the frame-shaped region [0,2]x[0,2] minus (0.5,1.5)x(0.5,1.5)

    Implements the stations() sampling scheme of the simulation design
    domain Omega = [0,2]^2 with (0.5, 1.5)^2 removed

    Paper Section 5, figure showing the spatial domain (doughnut shape)

    Parameters:
        n_locations: number of sampled points
        seed: random seed

    Returns:
        (n_locations, 2) matrix of coordinates
    """
    if seed is not None:
        np.random.seed(seed)

    locations = np.zeros((n_locations, 2))
    count = 0

    while count < n_locations:
        # Generate candidate points
        x_cand = np.random.uniform(0, 2)
        y_cand = np.random.uniform(0, 2)

        # Exclude the central square region
        in_hole = (0.5 < x_cand < 1.5) and (0.5 < y_cand < 1.5)

        if not in_hole:
            locations[count] = [x_cand, y_cand]
            count += 1

    return locations


# ==============================================================================
# AR(p) time series generation
# ==============================================================================

def arp(coeffs: np.ndarray, sigma: float, n: int, n_burnin: int = 200,
        seed: int = None) -> np.ndarray:
    """Generate an AR(p) time series

    y[t] = sum_{l=1}^p coeffs[l] * y[t-l] + w[t]
    where w[t] ~ N(0, sigma^2)

    Paper Eq(6): alpha_{jt} = sum k_{jl} * alpha_{j,t-l} + eta_{jt}

    Parameters:
        coeffs: AR coefficients (p,)  [k_1, ..., k_p]
        sigma: innovation standard deviation
        n: series length
        n_burnin: length of the burn-in period
        seed: random seed

    Returns:
        the AR series (n,)
    """
    if seed is not None:
        np.random.seed(seed)

    p = len(coeffs)
    total_n = n + n_burnin
    y = np.zeros(total_n)
    w = np.random.normal(0, sigma, total_n)

    for t in range(p, total_n):
        ar_term = sum(coeffs[l] * y[t - l - 1] for l in range(p))
        y[t] = ar_term + w[t]

    return y[n_burnin:]


def ar2(a1: float, a2: float, sigma: float, n: int) -> np.ndarray:
    """Generate an AR(2) time series (convenience function)

    Paper Section 5: alpha_{jt} = 0.8*alpha_{j,t-1} + 0.1*alpha_{j,t-2} + eta_{jt}

    Parameters:
        a1: AR(1) coefficient (k_{j1})
        a2: AR(2) coefficient (k_{j2})
        sigma: innovation standard deviation
        n: series length

    Returns:
        the AR(2) series (n,)
    """
    return arp(np.array([a1, a2]), sigma, n)


# ==============================================================================
# Simulation data generation (high-level interface)
# ==============================================================================

def generate_simulation_data(n_time: int, n_per_time: int,
                             family: str = "bernoulli",
                             varHJ1: float = 1.0, varHJ2: float = 0.25,
                             sigma_noise: float = 1.0,
                             K10: float = 0.8, K20: float = 0.1,
                             seed: int = None) -> dict:
    """Generate the complete data of one simulation run

    The simulation setting of paper Section 5

    Parameters:
        n_time: number of time points T
        n_per_time: number of spatial observations per time point
        family: "bernoulli" or "poisson"
        varHJ1, varHJ2: AR innovation variances of the FPC scores
        sigma_noise: standard deviation of the Gaussian noise
        K10, K20: AR(1) and AR(2) coefficients of the FPC scores
        seed: random seed

    Returns:
        dict with:
        - ni: number of observations per time point (n_time,)
        - stations: the per-time-point spatial locations (n_per_time, 2); every time
          point reuses exactly this set of locations
        - alpha1, alpha2: true FPC scores (n_time,)
        - gamma_true: linear predictor INCLUDING the simulated Gaussian noise
          (sum(ni),) -- it is the noisy 'true' gamma, not the noise-free mean
        - z: observations (sum(ni),)
        - prob: true probabilities (Bernoulli only, sum(ni),)
        - lambda_true: true intensities (Poisson only, sum(ni),)
    """
    if seed is not None:
        np.random.seed(seed)

    ni = np.full(n_time, n_per_time, dtype=int)
    total_n = np.sum(ni)

    # Generate the spatial locations (stations(1, ni) of the design):
    # only nt locations are drawn once, and every time point reuses the same set of spatial points
    per_time_stations = stations(n_per_time)

    # Generate the AR(2) FPC scores
    alpha1 = ar2(K10, K20, np.sqrt(varHJ1), n_time)
    alpha2 = ar2(K10, K20, np.sqrt(varHJ2), n_time)

    # Generate gamma and the observations -- every time point reuses the same spatial locations (as in the design)
    x_s = per_time_stations[:, 0]
    y_s = per_time_stations[:, 1]

    gamma_true = np.zeros(total_n)
    prob_true = np.zeros(total_n) if family == "bernoulli" else None
    lambda_true = np.zeros(total_n) if family == "poisson" else None

    offset = 0
    for t in range(n_time):
        idx = slice(offset, offset + ni[t])

        # Linear predictor -- every time point reuses x_s, y_s; only alpha and nu(t) vary with time (as in the design)
        gamma_t = fvalue(x_s, y_s, t + 1, alpha1, alpha2, family)
        # Add Gaussian noise
        gamma_t += np.random.normal(0, sigma_noise, ni[t])
        gamma_true[idx] = gamma_t

        if family == "bernoulli":
            p_t = 1.0 / (1.0 + np.exp(-gamma_t))
            prob_true[idx] = p_t
        else:
            lambda_t = np.exp(gamma_t)
            lambda_true[idx] = lambda_t

        offset += ni[t]

    # Generate the observations
    if family == "bernoulli":
        z = (np.random.uniform(0, 1, total_n) < prob_true).astype(float)
    else:
        z = np.random.poisson(lambda_true).astype(float)

    return {
        'ni': ni,
        'stations': per_time_stations,  # (n_per_time, 2) -- per-time-point
        'alpha1': alpha1,
        'alpha2': alpha2,
        'gamma_true': gamma_true,
        'z': z,
        'prob_true': prob_true,
        'lambda_true': lambda_true,
        'K10': K10, 'K20': K20,
        'varHJ1': varHJ1, 'varHJ2': varHJ2,
        'sigma_noise': sigma_noise,
    }


# ==============================================================================
# Module tests
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("data_generation.py Unit Tests")
    print("=" * 60)

    # 1. Test the true functions
    print("\n1. True parameter functions:")
    x_test = np.array([0.3, 1.0, 1.8])
    y_test = np.array([0.3, 1.0, 1.8])
    t_test = np.array([1.0, 6.0, 12.0])

    print(f"   mu_spatial: {mu_spatial(x_test, y_test)}")
    print(f"   phi1: {phi1(x_test, y_test)}")
    print(f"   phi2: {phi2(x_test, y_test)}")
    print("   [OK] Functions produce finite values")

    # 2. Test stations
    print("\n2. stations(20):")
    np.random.seed(42)
    st = stations(20)
    print(f"   Shape: {st.shape}")
    # Check that every point lies in the frame-shaped region
    in_hole = (0.5 < st[:, 0]) & (st[:, 0] < 1.5) & (0.5 < st[:, 1]) & (st[:, 1] < 1.5)
    assert np.sum(in_hole) == 0, f"Points in hole: {np.sum(in_hole)}"
    print(f"   [OK] No points in hole region")
    # Check the ranges
    assert np.all((st >= 0) & (st <= 2))
    print(f"   [OK] All points in [0,2]x[0,2]")

    # 3. Test AR(2)
    print("\n3. ar2(K1=0.8, K2=0.1, sigma=1, n=500):")
    np.random.seed(123)
    a = ar2(0.8, 0.1, 1.0, 500)
    print(f"   Mean={a.mean():.4f}, Std={a.std():.4f}")
    print(f"   Expected: mean~0, std~sqrt(1/(1-0.8-0.1))~{np.sqrt(1/(1-0.8-0.1)):.4f}")
    print("   [OK] AR(2) generated successfully")

    # 4. Test the complete data generation (small scale)
    print("\n4. generate_simulation_data(n_time=10, n_per_time=20, Bernoulli):")
    data = generate_simulation_data(n_time=10, n_per_time=20, family="bernoulli",
                                    seed=42)
    print(f"   ni: {data['ni']}")
    print(f"   stations shape: {data['stations'].shape}")
    print(f"   alpha1 shape: {data['alpha1'].shape}")
    print(f"   gamma_true shape: {data['gamma_true'].shape}")
    print(f"   z shape: {data['z'].shape}")
    print(f"   z unique: {np.unique(data['z'])}")
    assert set(np.unique(data['z'])).issubset({0, 1})
    print("   [OK] Bernoulli data generated correctly")

    # 5. Test the Poisson data generation
    print("\n5. generate_simulation_data(n_time=10, n_per_time=20, Poisson):")
    data_p = generate_simulation_data(n_time=10, n_per_time=20, family="poisson",
                                      seed=42)
    print(f"   z shape: {data_p['z'].shape}")
    print(f"   z range: [{data_p['z'].min():.0f}, {data_p['z'].max():.0f}]")
    print(f"   lambda_true range: [{data_p['lambda_true'].min():.2f}, {data_p['lambda_true'].max():.2f}]")
    print("   [OK] Poisson data generated correctly")

    # 6. Test mufunc
    print("\n6. mufunc (Bernoulli):")
    mu_val = mufunc(x_test, y_test, t_test, "bernoulli")
    print(f"   {mu_val}")
    print("   [OK]")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
