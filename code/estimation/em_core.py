"""
EM algorithm core module
========================
Pure-Python implementation that follows the algorithm of paper Section 4 point by point.

Contains:
- Helper functions: sub_matrix, sub_vector, flip_m, flip_v
- Link functions: b_prime, b_prime_prime (Bernoulli/Poisson)
- M-step updates: theta_mu_update, theta_nu_update, theta_b_update, theta_c_update
- sigma2_update_vem, sigma2_update_lem
- Theta_update_vem, Theta_update_lem
- Stiefel manifold optimisation: optim_sphere, obj_func
- AR coefficient estimation: D_elem, Dhat_p, dhat_j

Paper reference: Shen et al. (JASA) Section 4
"""

import os

import numpy as np

# Port-validation switch (off by default, does not affect the normal flow): when set to 1 safe_solve degrades to the bare
# solve as in the reference algorithm -- no NaN/Inf cleanup, no ridge regularisation, no stepwise
# regularisation boost, no least-squares fallback. It isolates the effect of the "numerical protection":
# The reference algorithm fails on a singular matrix (that seed is marked dead in the published runs) whereas the Python
# safe_solve "rescues" it and returns a solution, which may be a collapsed, garbage one.
_STRICT_SOLVE = os.environ.get('SEFPC_STRICT_SOLVE', '') == '1'


# ==============================================================================
# Helper functions
# ==============================================================================

def sub_matrix(A_m: np.ndarray, n_m: np.ndarray, i: int) -> np.ndarray:
    """Extract the sub-matrix of the i-th time point from the stacked matrix (1-based)"""
    if i == 1:
        return A_m[:int(n_m[0]), :].copy()
    start = int(np.sum(n_m[:i - 1]))
    end = int(np.sum(n_m[:i]))
    return A_m[start:end, :].copy()


def sub_vector(A_v: np.ndarray, n_v: np.ndarray, i: int) -> np.ndarray:
    """Extract the sub-vector of the i-th time point from the stacked vector (1-based)"""
    if i == 1:
        return A_v[:int(n_v[0])].copy()
    start = int(np.sum(n_v[:i - 1]))
    end = int(np.sum(n_v[:i]))
    return A_v[start:end].copy()


def flip_m(A: np.ndarray) -> np.ndarray:
    """Flip the columns of a matrix left to right"""
    return A[:, ::-1]


def flip_v(A: np.ndarray) -> np.ndarray:
    """Flip a vector top to bottom"""
    return A[::-1]


# ==============================================================================
# Numerical stability helpers
# ==============================================================================

def safe_solve(A: np.ndarray, b: np.ndarray, reg: float = 1e-8) -> np.ndarray:
    """Safely solve the linear system A @ x = b, with NaN/inf protection, adaptive regularisation and conditioning checks

    Strategy:
    1. Clean up NaN/Inf
    2. Set the initial regularisation adaptively from the median of the diagonal entries (not the maximum)
       -- so that it is not dominated by a few huge diagonal entries of the penalty matrix
    3. Try to solve; if that fails or the result contains NaN, raise the regularisation step by step (at most 5 times)
    4. Final fallback: the least-squares solution
    """
    if _STRICT_SOLVE:
# Bare fast-path solve as in the reference algorithm: solve through an LU factorisation -- no singularity
        # check, no iterative refinement, no ridge. On an ill-conditioned problem this yields the solution "of the original problem" (possibly
        # inexact) rather than being dragged by the regularisation towards a uniform distribution.
        # Note: np.linalg.solve raises LinAlgError on a fully singular matrix, which is stricter than the fast
# mode of the reference algorithm, so an LU factorisation reproduces its behaviour faithfully. Validation only.
        import scipy.linalg as _sla
        lu, piv = _sla.lu_factor(A)
        x = _sla.lu_solve((lu, piv), b)
        if not np.all(np.isfinite(x)):
            raise np.linalg.LinAlgError(
                'safe_solve(strict): solution not finite '
                '(A finite=%s, b finite=%s)' % (bool(np.all(np.isfinite(A))),
                                                bool(np.all(np.isfinite(b)))))
        return x

    A = np.nan_to_num(A, nan=0.0, posinf=1e10, neginf=-1e10)
    b = np.nan_to_num(b, nan=0.0, posinf=1e10, neginf=-1e10)
    # Use the median so that it is not dominated by extreme diagonal entries
    diag_abs = np.median(np.abs(np.diag(A)))
    if diag_abs < 1e-10:
        diag_abs = 1.0
    reg_val = max(reg, reg * diag_abs)

    for attempt in range(5):
        A_reg = A + reg_val * np.eye(A.shape[0])
        try:
            x = np.linalg.solve(A_reg, b)
            if not np.any(np.isnan(x)) and not np.any(np.isinf(x)):
                return x
        except np.linalg.LinAlgError:
            pass
        reg_val *= 10.0  # stepwise regularisation boost

    # Final fallback
    A_reg = A + reg_val * np.eye(A.shape[0])
    x, residuals, rank, s = np.linalg.lstsq(A_reg, b, rcond=None)
    return x


def ar_stationary(K: np.ndarray) -> bool:
    """Decide whether the AR(p) coefficients satisfy the stationarity condition

    Stationarity condition: every eigenvalue of the companion matrix has modulus < 1,
    equivalently every root of the characteristic polynomial 1 - K1 z - K2 z^2 - ... - Kp z^p lies outside the unit circle.

    Note: |K_i| < 1 coefficient by coefficient is neither sufficient for stationarity (e.g. AR(2) K=[0.95,0.5]
    satisfies it yet K1+K2>1, so it is not stationary) nor necessary (a stationary AR(2) may have
    K1>1). This test uses the companion-matrix eigenvalues and is therefore necessary and sufficient.

    Used as the acceptance test of the K update: a non-stationary K makes the AR prior of the variational/Kalman
    update of alpha nearly singular, so mean_alpha/HJ blow up numerically (HJ~1e35 and
    alpha~1e26 divergences have been observed).
    """
    K = np.asarray(K, dtype=float).ravel()
    p = len(K)
    if p == 0:
        return True
    if not np.all(np.isfinite(K)):
        return False
    C = np.zeros((p, p))
    C[0] = K
    if p > 1:
        C[1:, :-1] = np.eye(p - 1)
    return bool(np.all(np.abs(np.linalg.eigvals(C)) < 1.0))


# ==============================================================================
# Link functions (exponential family)
# ==============================================================================

def b_prime(x: np.ndarray, family: str) -> np.ndarray:
    """b'(x): first derivative of the exponential family
    Bernoulli (logit): exp(x)/(1+exp(x))
    Poisson (log):     exp(x)
    Paper Eq(1)
    """
    xc = np.clip(np.asarray(x, dtype=float), -50, 50)
    if family == "bernoulli":
        ex = np.exp(xc)
        return ex / (1.0 + ex)
    else:
        return np.exp(xc)


def b_prime_prime(x: np.ndarray, family: str) -> np.ndarray:
    """b''(x): second derivative of the exponential family
    Paper Eq(1)
    """
    xc = np.clip(np.asarray(x, dtype=float), -50, 50)
    if family == "bernoulli":
        ex = np.exp(xc)
        return ex / (1.0 + ex) ** 2
    else:
        return np.exp(xc)


# ==============================================================================
# Stiefel manifold optimisation
# ==============================================================================

def obj_func(x: np.ndarray, m: np.ndarray, A: np.ndarray) -> float:
    """Objective function of the Stiefel optimisation: (x-m)^T A (x-m)"""
    return float((x - m).T @ A @ (x - m))


def optim_sphere(theta_c0: np.ndarray, m: np.ndarray, A: np.ndarray,
                 max_iter: int = 200, tol: float = 0.01) -> np.ndarray:
    """Armijo line-search optimisation (sphere constraint)
    Corresponds to the reference optim_sphere() step
    Paper Eq(50-52)
    """
    theta = theta_c0.copy()
    alpha_bar, beta_s, sigma_armijo = 1.0, 0.1, 0.1

    theta = np.nan_to_num(theta, nan=0.0, posinf=1.0, neginf=-1.0)
    m = np.nan_to_num(m, nan=0.0, posinf=1.0, neginf=-1.0)
    for _ in range(max_iter):
        theta_k = theta.copy()
        eta = -2 * (A @ (theta_k - m) - theta_k * (theta_k @ A @ (theta_k - m)))
        if np.linalg.norm(eta) < 1e-15:
            break

        criteria, n_try, stopping = -1.0, 0, 1
        Rxk = np.zeros_like(theta_k)

        while criteria < -1e-10 and stopping < 100:
            coef = alpha_bar * (beta_s ** n_try)
            Rxk = theta_k + coef * eta
            norm_Rxk = np.linalg.norm(Rxk)
            f_Rxk = obj_func(Rxk / norm_Rxk, m, A)
            f_xk = obj_func(theta_k, m, A)
            criteria = f_xk - f_Rxk - sigma_armijo * coef * np.sum(eta ** 2)
            n_try += 1
            stopping += 1

        theta = Rxk / np.linalg.norm(Rxk)

        if np.linalg.norm(theta - theta_k) < tol:
            break

    return theta


# ==============================================================================
# M-step parameter updates
# Note: the formulas match the reference algorithm, where the penalty term is sigma2 * lambda * P
# ==============================================================================

def theta_mu_update(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                    theta_nu: np.ndarray, theta_b: np.ndarray, theta_c: np.ndarray,
                    Theta: np.ndarray, alphahat: np.ndarray,
                    Ps: np.ndarray, ni: np.ndarray,
                    sigma2: float, lambmus: float) -> np.ndarray:
    """M-step: update the spatial main-effect coefficients theta_mu

    Formula: theta_mu = (Sum B^T B + sigma2 * lambmus * P)^(-1) * Sum B^T * residual
    Corresponds to the reference theta_mu_update() step
    """
    n = len(ni)
    nb = Ps.shape[1]
    J = Theta.shape[1]
    temp = np.zeros(nb)
    temp2 = np.zeros((nb, nb))
    offset = 0

    for i in range(n):
        n_i = int(ni[i])
        idx = slice(offset, offset + n_i)
        gamma_i = np.clip(gamma_t[idx], -1e3, 1e3)
        B_i = B_t[idx]
        alpha_i = np.clip(alphahat[i * J:(i + 1) * J], -1e3, 1e3)
        c_i = c_t[i:i + 1]

        ct_dot_tc = (c_i @ theta_c).item()
        ct_dot_tnu = (c_i @ theta_nu).item()
        residual = (gamma_i - np.full(n_i, ct_dot_tnu)
                    - ct_dot_tc * (B_i @ theta_b)
                    - B_i @ Theta @ alpha_i)
        temp += B_i.T @ residual
        temp2 += B_i.T @ B_i
        offset += n_i

    # Same as the reference algorithm: (temp2 + sigma2 * lambmus * P) @ theta_mu = temp
    A = temp2 + sigma2 * lambmus * Ps
    return np.clip(safe_solve(A, temp), -1e4, 1e4)


def theta_nu_update(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                    theta_mu: np.ndarray, theta_b: np.ndarray, theta_c: np.ndarray,
                    Theta: np.ndarray, alphahat: np.ndarray,
                    Pt: np.ndarray, ni: np.ndarray,
                    sigma2: float, lambmut: float) -> np.ndarray:
    """M-step: update the temporal main-effect coefficients theta_nu

    Formula: theta_nu = (Sum n_t*c*c^T + sigma2*lambmut*P_t)^(-1) * Sum sum(residual)*c
    Corresponds to the reference theta_nu_update() step
    """
    nc = Pt.shape[1]
    J = Theta.shape[1]
    temp = np.zeros(nc)
    temp2 = np.zeros((nc, nc))
    offset = 0

    for i in range(len(ni)):
        n_i = int(ni[i])
        idx = slice(offset, offset + n_i)
        gamma_i = np.clip(gamma_t[idx], -1e3, 1e3)
        B_i = B_t[idx]
        alpha_i = np.clip(alphahat[i * J:(i + 1) * J], -1e3, 1e3)
        c_i = c_t[i:i + 1]

        ct_dot_tc = (c_i @ theta_c).item()
        residual = (gamma_i - B_i @ theta_mu
                    - ct_dot_tc * (B_i @ theta_b)
                    - B_i @ Theta @ alpha_i)
        temp += c_i.T.ravel() * np.sum(residual)
        temp2 += n_i * c_i.T @ c_i
        offset += n_i

    # Same as the reference algorithm: (temp2 + sigma2 * lambmut * Pt)
    A = temp2 + sigma2 * lambmut * Pt
    return np.clip(safe_solve(A, temp), -1e4, 1e4)


def theta_b_update(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                   theta_mu: np.ndarray, theta_nu: np.ndarray, theta_c: np.ndarray,
                   thetab0: np.ndarray, Theta: np.ndarray, alphahat: np.ndarray,
                   Ps: np.ndarray, ni: np.ndarray,
                   sigma2: float, lambmus: float) -> np.ndarray:
    """M-step: update the spatial interaction coefficients theta_b (sphere constraint) -- paper Eq(50-52)

    Formula: theta_b = argmin_{||x||=1} (x-m)^T @ A @ (x-m)
    where A = Sum(beta_t^2 * B^T B) + sigma2 * lambmus * P
         m = A^(-1) * Sum(beta_t * B^T * residual)
    Corresponds to the reference theta_b_update() step
    """
    n = len(ni)
    nb = Ps.shape[1]
    J = Theta.shape[1]
    temp2 = np.zeros((nb, nb))
    m_vec = np.zeros(nb)
    offset = 0

    for i in range(n):
        n_i = int(ni[i])
        idx = slice(offset, offset + n_i)
        gamma_i = np.clip(gamma_t[idx], -1e3, 1e3)
        B_i = B_t[idx]
        alpha_i = np.clip(alphahat[i * J:(i + 1) * J], -1e3, 1e3)
        c_i = c_t[i:i + 1]

        ct_dot_tnu = (c_i @ theta_nu).item()
        beta_i = np.clip((c_i @ theta_c).item(), -1e3, 1e3)
        residual = (gamma_i - B_i @ theta_mu - np.full(n_i, ct_dot_tnu)
                    - B_i @ Theta @ alpha_i)
        m_vec += beta_i * B_i.T @ np.clip(residual, -1e3, 1e3)
        temp2 += (beta_i ** 2) * B_i.T @ B_i
        offset += n_i

    # Same as the reference algorithm: A = temp2 + sigma2 * lambmus * P
    A = temp2 + sigma2 * lambmus * Ps
    m_for_opt = safe_solve(A, m_vec)
    return optim_sphere(thetab0, m_for_opt, A)


def theta_c_update(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                   theta_mu: np.ndarray, theta_nu: np.ndarray,
                   theta_b: np.ndarray, theta_c0: np.ndarray,
                   Theta: np.ndarray, alphahat: np.ndarray,
                   Pt: np.ndarray, ni: np.ndarray,
                   sigma2: float, lambmut: float,
                   family: str = "bernoulli",
                   use_sphere: bool = False) -> np.ndarray:
    """M-step: update the temporal interaction coefficients theta_c -- paper Eq(55-57)

    Corresponds to the reference theta_c_update() step

    Note:
    - VEM: theta_c_t = m_t (assigned directly, no sphere optimisation)
    - LEM: theta_c_t = m_t (also assigned directly)
    - the sphere optimisation is only enabled when the user asks for it explicitly (use_sphere=True)
    """
    nc = Pt.shape[1]
    J = Theta.shape[1]
    temp2 = np.zeros((nc, nc))
    m_vec = np.zeros(nc)
    offset = 0

    for i in range(len(ni)):
        n_i = int(ni[i])
        idx = slice(offset, offset + n_i)
        gamma_i = np.clip(gamma_t[idx], -1e3, 1e3)
        B_i = B_t[idx]
        alpha_i = np.clip(alphahat[i * J:(i + 1) * J], -1e3, 1e3)
        c_i = c_t[i:i + 1]

        ct_dot_tnu = (c_i @ theta_nu).item()
        gamma_residual = (gamma_i - B_i @ theta_mu
                          - np.full(n_i, ct_dot_tnu)
                          - B_i @ Theta @ alpha_i)
        beta_i = np.clip(B_i @ theta_b, -1e3, 1e3)  # (n_i,)

        m_vec += c_i.T.ravel() * np.clip(float(np.dot(beta_i, gamma_residual)), -1e3, 1e3)
        temp2 += np.clip(float(np.sum(beta_i ** 2)), -1e6, 1e6) * c_i.T @ c_i
        offset += n_i

    # Same as the reference algorithm: A = temp2 + sigma2 * lambmut * Pt
    A = temp2 + sigma2 * lambmut * Pt
    m_for_opt = safe_solve(A, m_vec)

    if use_sphere and family == "bernoulli":
        return optim_sphere(theta_c0, m_for_opt, A)
    else:
        # Unconstrained solution: clipped so that the overflow does not propagate into the beta_i computation of theta_b_update
        return np.clip(m_for_opt, -1e3, 1e3)


# ==============================================================================
# sigma^2 update (two versions, VEM and LEM)
# ==============================================================================

def sigma2_update_vem(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                      theta_mu: np.ndarray, theta_nu: np.ndarray,
                      theta_b: np.ndarray, theta_c: np.ndarray,
                      Theta: np.ndarray, alphahat: np.ndarray,
                      Sigma_alpha: np.ndarray,  # var_alpha (J*n,)
                      var_gamma: np.ndarray,    # var_gamma (sum(ni),)
                      ni: np.ndarray) -> float:
    """M-step VEM: update the noise variance sigma^2

    Formula: sigma^2 = 1/sum(ni) * sum_t { ||residual||^2 + trace(B*Theta*Sigma*Theta'*B')
                                         + trace(Gamma) }
    Corresponds to the reference sigma2_update() of the VEM M-step
    """
    J = Theta.shape[1]
    n_total = np.sum(ni)
    sigma2hat = 0.0
    offset = 0

    for i in range(len(ni)):
        n_i = int(ni[i])
        idx = slice(offset, offset + n_i)
        gamma_i = np.clip(gamma_t[idx], -1e3, 1e3)
        B_i = B_t[idx]
        c_i = c_t[i:i + 1]
        alpha_i = np.clip(alphahat[i * J:(i + 1) * J], -1e3, 1e3)
        sigmat_i = Sigma_alpha[i * J:(i + 1) * J]  # (J,) variance vector
        gamma_var_i = var_gamma[idx]  # (n_i,)

        ct_dot_tnu = (c_i @ theta_nu).item()
        ct_dot_tc = (c_i @ theta_c).item()

        residual = (gamma_i - B_i @ theta_mu - np.full(n_i, ct_dot_tnu)
                    - ct_dot_tc * (B_i @ theta_b)
                    - B_i @ Theta @ alpha_i)

        # trace(B*Theta*Sigma*Theta'*B')
        B_theta = B_i @ Theta  # (n_i, J)
        trace_term = 0.0
        for j in range(J):
            trace_term += sigmat_i[j] * np.sum(B_theta[:, j] ** 2)

        # trace(Gamma)
        trace_gamma = np.sum(gamma_var_i)

        sigma2hat += np.sum(residual ** 2) + trace_term + trace_gamma
        offset += n_i

    return max(sigma2hat / n_total, 1e-6)


def sigma2_update_lem(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                      theta_mu: np.ndarray, theta_nu: np.ndarray,
                      theta_b: np.ndarray, theta_c: np.ndarray,
                      Theta: np.ndarray, alphahat: np.ndarray,
                      Sigmahat: np.ndarray,   # (J*n, J) covariance blocks
                      Gammahat: np.ndarray,   # (n*ntmax, ntmax) Gamma storage
                      covGammaAlpha: np.ndarray,  # (J*n, ntmax) cross-cov
                      ni: np.ndarray) -> float:
    """M-step LEM: update the noise variance sigma^2 -- corresponds to the reference sigma2_update() of the LEM M-step

    Formula: sigma^2 = 1/sum(ni) * sum_t {
        ||residual||^2 + trace(B@Theta@Sigma@Theta'@B') + trace(Gamma)
        - 2 * trace(B@Theta@covGammaAlpha)
    }
    """
    J = Theta.shape[1]
    n_total = np.sum(ni)
    ntmax = int(np.max(ni))
    sigma2hat = 0.0
    offset = 0

    for i in range(len(ni)):
        n_i = int(ni[i])
        idx = slice(offset, offset + n_i)
        gamma_i = np.clip(gamma_t[idx], -1e3, 1e3)
        B_i = B_t[idx]
        c_i = c_t[i:i + 1]
        alpha_i = np.clip(alphahat[i * J:(i + 1) * J], -1e3, 1e3)

        # LEM Sigmahat is (J*n, J), extract block
        sigmat_i = Sigmahat[i * J:(i + 1) * J, :]  # (J, J)

        # LEM Gammahat is (n*ntmax, ntmax), extract sub-block
        gamma_cov_i = Gammahat[i * ntmax:i * ntmax + n_i, :n_i]  # (n_i, n_i)

        # LEM covGammaAlpha is (J*n, ntmax)
        cov_ga_i = covGammaAlpha[i * J:(i + 1) * J, :n_i]  # (J, n_i)

        ct_dot_tnu = (c_i @ theta_nu).item()
        ct_dot_tc = (c_i @ theta_c).item()

        residual = (gamma_i - B_i @ theta_mu - np.full(n_i, ct_dot_tnu)
                    - ct_dot_tc * (B_i @ theta_b)
                    - B_i @ Theta @ alpha_i)

        B_theta = B_i @ Theta  # (n_i, J)

        # trace(B*Theta*Sigma*Theta'*B') = sum_{j,k} Sigma_{j,k} * (B_theta_j^T @ B_theta_k)
        trace1 = np.trace(B_theta @ sigmat_i @ B_theta.T)

        # trace(Gamma)
        trace2 = np.trace(gamma_cov_i)

        # -2 * trace(B*Theta*covGammaAlpha)
        trace3 = 2.0 * np.trace(B_theta @ cov_ga_i)

        sigma2hat += np.sum(residual ** 2) + trace1 + trace2 - trace3
        offset += n_i

    return max(sigma2hat / n_total, 1e-6)


# ==============================================================================
# Theta updates (two versions, VEM and LEM)
# ==============================================================================

def Theta_update_vem(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                     theta_mu: np.ndarray, theta_nu: np.ndarray,
                     theta_b: np.ndarray, theta_c: np.ndarray,
                     Theta: np.ndarray, alphahat: np.ndarray, Sigmahat: np.ndarray,
                     P: np.ndarray, ni: np.ndarray,
                     sigma2: float, lambpc: float) -> np.ndarray:
    """M-step VEM: update the FPC loading matrix Theta -- paper Eq(59-60)

    Formula: Theta_j = (Sum[ (alpha_j^2 + sigma_alpha_j) * B^T B ] + sigma2*lambpc*P)^(-1)
                  * Sum[ B^T * (residual * alpha_j - Sum_{k!=j} alpha_k*alpha_j * B*Theta_k) ]

    Corresponds to the reference Theta_update() of the VEM M-step
    """
    n_t = len(ni)
    J = Theta.shape[1]
    nb = B_t.shape[1]
    Theta_bc = np.outer(theta_b, theta_c)
    Thetahat = np.zeros((nb, J))

    for j in range(J):
        temp = np.zeros((nb, nb))
        temp2 = np.zeros(nb)
        offset = 0

        for t in range(n_t):
            n_i = int(ni[t])
            idx = slice(offset, offset + n_i)
            Bt = B_t[idx]
            gammat = gamma_t[idx]
            ct = c_t[t:t + 1].T
            alphat = alphahat[t * J:(t + 1) * J]
            Sigmat_j = Sigmahat[t * J + j]  # VEM: Sigma stored as (J*n,) vector

            temp += (alphat[j] ** 2 + Sigmat_j) * Bt.T @ Bt

            # temp3 = Sum_{k!=j} alpha_k * alpha_j * B * Theta_k
            temp3 = np.zeros(n_i)
            for k in range(J):
                if k != j:
                    temp3 += alphat[k] * alphat[j] * (Bt @ Theta[:, k])

            ct_dot_tnu = np.dot(ct.ravel(), theta_nu)
            ct_dot_tc = np.dot(ct.ravel(), theta_c)
            # Reference: residual = gammat - Bt*theta_mu - tem*ones - Bt*Theta_bc*ct
            # Note Bt*Theta_bc*ct = Bt*(theta_b kron theta_c')*ct = (ct' theta_c)*Bt theta_b
            # so only one term has to be kept, it must not be subtracted twice!
            residual = (gammat - Bt @ theta_mu - np.full(n_i, ct_dot_tnu)
                       - (Bt @ Theta_bc @ ct).ravel())
            temp2 += Bt.T @ (residual * alphat[j] - temp3)
            offset += n_i

        A = temp + sigma2 * lambpc * P
        Thetahat[:, j] = safe_solve(A, temp2)

    # Note: no orthogonalisation here!
    # The reference algorithm deliberately does not orthogonalise inside Theta_update(); the orthogonalisation is performed by
    # the HJ-weighted symmetric eigendecomposition Theta * HJ * Theta^T performed in the EM loop.
    # Paper Eq(60): applying the spectral decomposition Theta*HJ*Theta^T = Q*D*Q^T yields an orthonormal Theta
    return Thetahat


def Theta_update_lem(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                     theta_mu: np.ndarray, theta_nu: np.ndarray,
                     theta_b: np.ndarray, theta_c: np.ndarray,
                     Theta: np.ndarray, alphahat: np.ndarray,
                     Sigmahat: np.ndarray,     # (J*n, J) full covariance blocks
                     covGammaAlpha: np.ndarray, # (J*n, ntmax)
                     P: np.ndarray, ni: np.ndarray,
                     sigma2: float, lambpc: float) -> np.ndarray:
    """M-step LEM: update the FPC loading matrix Theta

    Formula: Theta_j = (Sum[ (alpha_j^2 + Sigma_{j,j}) * B^T B ] + sigma2*lambpc*P)^(-1)
                  * Sum[ B^T * (residual*alpha_j - Sum_{k!=j} (alpha_k*alpha_j + Sigma_{k,j})*B*Theta_k
                                + covGammaAlpha_j) ]

    Corresponds to the reference Theta_update() of the LEM M-step
    """
    n_t = len(ni)
    J = Theta.shape[1]
    nb = B_t.shape[1]
    Theta_bc = np.outer(theta_b, theta_c)
    Thetahat = np.zeros((nb, J))

    for j in range(J):
        temp = np.zeros((nb, nb))
        temp2 = np.zeros(nb)
        offset = 0

        for t in range(n_t):
            n_i = int(ni[t])
            idx = slice(offset, offset + n_i)
            Bt = B_t[idx]
            gammat = gamma_t[idx]
            ct = c_t[t:t + 1].T
            alphat = alphahat[t * J:(t + 1) * J]
            Sigmat = Sigmahat[t * J:(t + 1) * J, :]  # (J, J)

            # covGammaAlpha_j for component j at time t
            covGA_j = covGammaAlpha[t * J + j, :n_i]  # (n_i,)

            temp += (alphat[j] ** 2 + Sigmat[j, j]) * Bt.T @ Bt

            # temp3 = Sum_{k!=j} (alpha_k*alpha_j + Sigma_{k,j}) * B * Theta_k
            temp3 = np.zeros(n_i)
            for k in range(J):
                if k != j:
                    temp3 += (alphat[k] * alphat[j] + Sigmat[k, j]) * (Bt @ Theta[:, k])

            ct_dot_tnu = np.dot(ct.ravel(), theta_nu)
            ct_dot_tc = np.dot(ct.ravel(), theta_c)
            # Reference: residual = gammat - Bt*theta_mu - tem*ones - Bt*Theta_bc*ct
            # Note Bt*Theta_bc*ct = Bt*(theta_b kron theta_c')*ct = (ct' theta_c)*Bt theta_b
            # so only one term has to be kept, it must not be subtracted twice!
            residual = (gammat - Bt @ theta_mu - np.full(n_i, ct_dot_tnu)
                       - (Bt @ Theta_bc @ ct).ravel())
            temp2 += Bt.T @ (residual * alphat[j] - temp3 + covGA_j)
            offset += n_i

        A = temp + sigma2 * lambpc * P
        Thetahat[:, j] = safe_solve(A, temp2)

    return Thetahat


# ==============================================================================
# AR coefficient estimation (used by LEM, with the Vhat covariance)
# ==============================================================================

def D_elem_vhat(i: int, k: int, j: int, n_D: int, alphahat: np.ndarray,
                 Vhat: np.ndarray) -> float:
    """Component of the AR(p) coefficient estimation -- element of the D matrix (LEM version, with the Vhat covariance)

    Corresponds to the reference D_elem() of the LEM path (with the Vhat argument)
    p is derived from the number of columns of Vhat: Vhat.n_cols = (p+1)*J
    """
    J = len(alphahat) // n_D
    p = Vhat.shape[1] // J - 1
    # Note: the reference loop for(l=i; l<=n_D+1-k; l++) includes its upper bound
    # Python range(i, n_D+2-k) reproduces it correctly: the upper bound n_D+1-k is included, i.e. exclusive=n_D+2-k
    elem = 0.0
    if k - i >= 0:
        for l in range(i, n_D + 2 - k):
            elem += alphahat[(l - 1) * J + j - 1] * alphahat[(k + l - i - 1) * J + j - 1]
            elem += Vhat[(l - 1) * J + j - 1, (p - k + i) * J + j - 1]
    else:
        for l in range(i, n_D + 2 - k):
            elem += alphahat[(l - 1) * J + j - 1] * alphahat[(k + l - i - 1) * J + j - 1]
            elem += Vhat[(l + k - i - 1) * J + j - 1, (p - i + k) * J + j - 1]
    return elem


def D_elem(i: int, k: int, j: int, n_D: int, p: int, alphahat: np.ndarray) -> float:
    """Component of the AR(p) coefficient estimation -- element of the D matrix (VEM version, without Vhat)

    Corresponds to the reference D_elem() of the VEM path (without the Vhat argument)
    """
    # Note: the reference loop for(l=i; l<=n_D+1-k; l++) includes its upper bound
    # Python range(i, n_D+2-k) reproduces it correctly
    J = len(alphahat) // n_D
    elem = 0.0
    if k - i >= 0:
        for l in range(i, n_D + 2 - k):
            elem += alphahat[(l - 1) * J + j - 1] * alphahat[(k + l - i - 1) * J + j - 1]
    else:
        for l in range(i, n_D + 2 - k):
            elem += alphahat[(l - 1) * J + j - 1] * alphahat[(k + l - i - 1) * J + j - 1]
    return elem


def Dhat_p(j: int, n_D: int, p: int, alphahat: np.ndarray) -> np.ndarray:
    """D matrix of the AR(p) -- VEM version"""
    D = np.zeros((p, p))
    for m in range(2, p + 2):
        for n_idx in range(2, p + 2):
            D[m - 2, n_idx - 2] = D_elem(m, n_idx, j, n_D, p, alphahat)
    return D


def D_elem_vem(i: int, k: int, j: int, n_D: int, p: int, alphahat: np.ndarray,
               var_alpha: np.ndarray) -> float:
    """Component of the AR(p) coefficient estimation -- element of the D matrix (VEM version, with the mean-field variance correction)

    The D_j = E[alpha_j alpha_j'] of the paper under the mean-field posterior:
        E[alpha_{j,l} alpha_{j,m}] = omega_{j,l} omega_{j,m} + var_alpha_{j,l} * 1{l == m}
    so only the diagonal entries (i == k) receive the var_alpha correction (the cross-time covariance is zero).
    Every element of dhat_j is off-diagonal (1 versus q>=2), so it is unaffected and dhat_j is reused.
    """
    J = len(alphahat) // n_D
    elem = 0.0
    for l in range(i, n_D + 2 - k):
        elem += alphahat[(l - 1) * J + j - 1] * alphahat[(k + l - i - 1) * J + j - 1]
        if i == k:
            elem += var_alpha[(l - 1) * J + j - 1]
    return elem


def Dhat_p_vem(j: int, n_D: int, p: int, alphahat: np.ndarray,
               var_alpha: np.ndarray) -> np.ndarray:
    """D matrix of the AR(p) -- VEM version (with the mean-field variance correction)"""
    D = np.zeros((p, p))
    for m in range(2, p + 2):
        for n_idx in range(2, p + 2):
            D[m - 2, n_idx - 2] = D_elem_vem(m, n_idx, j, n_D, p, alphahat, var_alpha)
    return D


def Dhat_p_vhat(j: int, n_D: int, p: int, alphahat: np.ndarray, Vhat: np.ndarray) -> np.ndarray:
    """D matrix of the AR(p) -- LEM version (including Vhat)"""
    D = np.zeros((p, p))
    for m in range(2, p + 2):
        for n_idx in range(2, p + 2):
            D[m - 2, n_idx - 2] = D_elem_vhat(m, n_idx, j, n_D, alphahat, Vhat)
    return D


def dhat_j(j: int, n_D: int, p: int, alphahat: np.ndarray) -> np.ndarray:
    """d vector of the AR(p) -- VEM version"""
    d = np.zeros(p)
    for q in range(2, p + 2):
        d[q - 2] = D_elem(1, q, j, n_D, p, alphahat)
    return d


def dhat_j_vhat(j: int, n_D: int, p: int, alphahat: np.ndarray, Vhat: np.ndarray) -> np.ndarray:
    """d vector of the AR(p) -- LEM version (including Vhat)"""
    d = np.zeros(p)
    for q in range(2, p + 2):
        d[q - 2] = D_elem_vhat(1, q, j, n_D, alphahat, Vhat)
    return d
