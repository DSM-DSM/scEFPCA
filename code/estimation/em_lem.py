"""
LEM (Laplace EM) -- E-step + main loop
======================================
Pure-Python implementation of the LEM path (Bernoulli and Poisson share this code).

Contains:
- Update_Mode: Newton-Raphson mode update
- Tcreate: state transition matrix of the AR(p) process
- kalmanfilter: Kalman forward filter
- statesmooth: Rauch-Tung-Striebel backward smoother
- EMalgorithm_LEM: the LEM main loop (E-step Laplace + Kalman + M-step)

Paper Eq(14-28): Laplace approximation + Kalman filter/smoother E-step
"""

import os

import numpy as np
from em_core import (sub_matrix, sub_vector,
                       theta_mu_update, theta_nu_update, theta_b_update, theta_c_update,
                       sigma2_update_lem, Theta_update_lem,
                       D_elem_vhat, Dhat_p_vhat, dhat_j_vhat,
                       flip_m, flip_v, safe_solve, ar_stationary)

# Diagnostic: the raw condition number of Dphat at every K update (accumulated over the whole EM run, for troubleshooting)
_DIAG_COND_DPHAT = []

# Diagnostic: when SEFPC_DUMP_ESTEP1=<dir> is set, export the intermediate quantities of the first E-step iteration
# (x_update/diagGamma/gammahat/alphahat/Vhat) for a term-by-term comparison with the reference implementation.
_DUMP_DIR = os.environ.get('SEFPC_DUMP_ESTEP1', '')

# Monitoring mode (certified re-runs of diverged seeds): SEFPC_MONITOR=1 lifts the sigma2>100 divergence early stop
# (only the non-finite check remains), records the parameter trajectory round by round, and is bounded by a wall-clock cap (SEFPC_WALLCAP, seconds).
# Purpose: check whether the truth-free relative criterion (sigma2 > 1e3 * its own initial value) catches the same batch of diverged seeds.
_MONITOR = os.environ.get('SEFPC_MONITOR', '') == '1'
_WALLCAP = float(os.environ.get('SEFPC_WALLCAP', '0') or 0)


def _dump(name, arr):
    if _DUMP_DIR:
        np.savetxt(os.path.join(_DUMP_DIR, 'py_e1_' + name + '.csv'),
                   np.asarray(arr), delimiter=',', fmt='%.17e')


def Update_Mode(z: np.ndarray, gamma_old: np.ndarray, family: str) -> tuple:
    """LEM E-step: Newton-Raphson mode update

    Corresponds to the reference Update_Mode()

    Bernoulli:
        x_update = gamma + (1+exp(gamma))^2 * z / exp(gamma) - (1+exp(gamma))
        diagGamma = (1+exp(gamma))^2 / exp(gamma)

    Poisson:
        x_update = gamma + (z - exp(gamma)) / exp(gamma)
        diagGamma = 1 / exp(gamma)

    Paper Eq(14-15)
    """
    n = len(z)
    x_update = np.zeros(n)
    diagGamma = np.zeros(n)

    if family == "bernoulli":
        # numerically stable handling
        gamma_clipped = np.clip(gamma_old, -50, 50)
        ex = np.exp(gamma_clipped)
        x_update = gamma_clipped + (1.0 + ex) ** 2 * z / np.maximum(ex, 1e-10) - (1.0 + ex)
        diagGamma = (1.0 + ex) ** 2 / np.maximum(ex, 1e-10)
    else:  # Poisson
        gamma_clipped = np.clip(gamma_old, -50, 50)
        ex = np.exp(gamma_clipped)
        x_update = gamma_clipped + (z - ex) / np.maximum(ex, 1e-10)
        diagGamma = 1.0 / np.maximum(ex, 1e-10)

    return x_update, diagGamma


def Tcreate(K0: np.ndarray, J: int, p: int) -> np.ndarray:
    """Construct the state transition matrix T of the AR(p) process

    Corresponds to the reference Tcreate()

    T = [[k1*I_J, k2*I_J, ..., kp*I_J, 0_J],
         [I_{p*J},             0_{p*J, J}]]

    dim: ((p+1)*J, (p+1)*J)
    """
    if p == 0:
        return np.eye(J)
    dim = (p + 1) * J
    T = np.zeros((dim, dim))
    # First row: [k1*I_J, k2*I_J, ..., kp*I_J, 0]
    for i in range(p):
        T[:J, i * J:(i + 1) * J] = K0[i] * np.eye(J)
    # Shift down: [I_{p*J}, 0]
    if p > 0:
        T[J:, :p * J] = np.eye(p * J)
    return T


def kalmanfilter(x_update: np.ndarray, diagGamma: np.ndarray,
                 B: np.ndarray, theta_mu: np.ndarray, theta_nu: np.ndarray,
                 theta_b: np.ndarray, theta_c: np.ndarray,
                 c_t: np.ndarray, HJ0: np.ndarray, Theta0: np.ndarray,
                 T_base: np.ndarray, ni: np.ndarray,
                 sigma20: float) -> dict:
    """Kalman forward filter (a strict match of the reference kalmanfilter() of the LEM path)

    State vector: x_t = [tilde_gamma_t, beta_t], beta_t = (alpha_{t+p},...,alpha_t)
    where tilde_gamma_t = gamma_t - B*theta_mu - nu_t - B*theta_b*(theta_c^T c_t)
    (the interaction term is added back through mut_tilde of the prediction step, see below)

    State equation:
        x_{t+1} = T_t * x_t + mu_tilde_t + eta_t,  eta_t ~ N(0, barH_t)

    Observation equation:
        y_t = S_tilde * x_t + epsilon_t,  epsilon_t ~ N(0, Gamma_t)

    Reference flow (for every time point t):
        1. bt/Qt = the *predicted* state of the current time (b1/Q1 at t=1)
        2. innovation vt = y_t - S_tilde @ bt, where y_t = x_update_t - Bt@theta_mu - nu_t
        3. Ft = Qt[:nt,:nt] + Gamma_t  (S=[I,0] selects the upper-left block of Qt)
        4. update: btt = bt + Qt S^T Ft^-1 vt;  Qtt = Qt - Qt S^T Ft^-1 S Qt
        5. predict the next step: bt_next = T_t @ btt + mut_tilde;
                       Qt_next = T_t @ Qtt @ T_t^T + barH_t
        6. store the *predicted* state for the smoother (the smoother reads these b_kal/Q_kal buffers)

    Note: as in the reference algorithm, this implementation requires every nt to be equal (fixed state dimension).
    Paper Eq(16-21)
    """
    n_kal = len(ni)
    J = HJ0.shape[0]
    p = T_base.shape[0] // J - 1
    ntmax = int(np.max(ni))
    # The state dimension is fixed at ntmax + (p+1)*J (matching the size of the bt_store/Qt_store buffers).
    # The gamma slots always span ntmax, only their first nt entries are observed at each time (selected by S_tilde) and the unobserved slots
    # are padded with 0. With a fixed nt, ntmax == nt and this is exactly equivalent to the original per-time-point dimension.
    dim_state = ntmax + (p + 1) * J

    Theta_bc = np.outer(theta_b, theta_c)

    # Initial state b1/Q1 = the prediction of time 1 (the first n1+(p+1)*J positions are valid, the rest are 0)
    B1 = B[:int(ni[0])]
    c1 = c_t[0:1].T  # (nc, 1)
    b1_gamma = (B1 @ Theta_bc @ c1).ravel()
    n1 = int(ni[0])
    dim1 = n1 + (p + 1) * J
    b1 = np.zeros(dim_state)
    b1[:dim1] = np.concatenate([b1_gamma, np.zeros((p + 1) * J)])
    Q1 = np.eye(dim_state)
    Q1[:n1, :n1] = sigma20 * np.eye(n1)

    # Storage: b/Q hold the *predicted* state (a_{t|t-1}, P_{t|t-1} of time t)
    b_store = []
    Q_store = []
    invF_store = []
    v_store = []

    bt = b1.copy()
    Qt = Q1.copy()

    for t in range(n_kal):
        nt = int(ni[t])
        idx = slice(int(np.sum(ni[:t])), int(np.sum(ni[:t + 1])))

        gammat_vec = x_update[idx]
        diagGammat_vec = diagGamma[idx]
        Bt = B[idx]
        ct = c_t[t:t + 1].T  # (nc, 1)

        # Store the predicted state of the current time (used by the smoother)
        b_store.append(bt.copy())
        Q_store.append(Qt.copy())

        # ---- Build the system matrices (state dimension fixed at dim_state) ----

        # S_tilde = [I_nt, 0_{(nt, dim_state-nt)}] -- only the first nt gamma slots are observed
        S_tilde = np.hstack([np.eye(nt), np.zeros((nt, dim_state - nt))])

        # mut_tilde: B*theta_b*theta_c^T*ct (the interaction effect enters the state transition), gamma slots padded to ntmax
        BtThbcCt = (Bt @ Theta_bc @ ct).ravel()
        mut_tilde = np.concatenate([BtThbcCt, np.zeros(dim_state - nt)])

        # T_t = [[0_{(ntmax,ntmax)}, T_t_upper_padded],
        #        [0_{((p+1)*J,ntmax)}, T_base]]
        # BtThS = [0_{nt x pJ}, Bt @ Theta0], T_t_upper = BtThS @ T_base (nt, (p+1)*J)
        # beta is mapped only onto the first nt gamma slots, the rest is padded with 0
        BtTheta0 = Bt @ Theta0  # (nt, J)
        BtTheta0_padded = np.hstack([np.zeros((nt, p * J)), BtTheta0])  # (nt, (p+1)*J)
        T_t_upper = BtTheta0_padded @ T_base  # (nt, (p+1)*J)
        T_t_upper_padded = np.vstack([T_t_upper, np.zeros((ntmax - nt, (p + 1) * J))])
        T_t = np.vstack([
            np.hstack([np.zeros((ntmax, ntmax)), T_t_upper_padded]),
            np.hstack([np.zeros(((p + 1) * J, ntmax)), T_base])
        ])

        # barH_t: innovation covariance diag[sigma2*I_ntmax, HJ, 0_{pJ x pJ}]
        barH_t = np.diag(np.concatenate([sigma20 * np.ones(ntmax), np.diag(HJ0), np.zeros(p * J)]))

        # Gamma_t: observation noise
        Gamma_t = np.diag(diagGammat_vec)

        # ---- Innovation (compare the reference: vt = gammat - Bt*theta_mu - tem2*ones - S_tilde*bt) ----
        # Note: in numpy 2.x float() does not accept arrays with ndim>0, .item() must be used
        ct_dot_tnu = (ct.T @ theta_nu).item()
        vt = gammat_vec - Bt @ theta_mu - ct_dot_tnu * np.ones(nt) - S_tilde @ bt

        # Innovation covariance (reference: Ft = Qt[0:nt, 0:nt] + Gammat; S=[I,0] is equivalent)
        Ft = Qt[:nt, :nt] + Gamma_t
        invFt = safe_solve(Ft, np.eye(nt))

        # ---- Kalman update ----
        K_gain = Qt @ S_tilde.T @ invFt
        btt = bt + K_gain @ vt
        Qtt = Qt - K_gain @ S_tilde @ Qt

        invF_store.append(invFt)
        v_store.append(vt)

        # ---- Predict the next step (reference: bt_store = T_t*btt + mut_tilde) ----
        if t < n_kal - 1:
            bt = T_t @ btt + mut_tilde
            Qt = T_t @ Qtt @ T_t.T + barH_t

    return {
        'b': b_store, 'Q': Q_store,
        'invF': invF_store, 'v': v_store
    }


def statesmooth(B: np.ndarray, Theta0: np.ndarray,
                invF: list, Q: list, b: list, v: list,
                ni: np.ndarray, T_base: np.ndarray) -> dict:
    """Kalman backward smoothing (a strict match of the reference statesmooth() of the LEM path)

    Backward recursion (the Koopman smoother, using the *predicted* quantities b[t]/Q[t] = a_{t|t-1}/P_{t|t-1}):
        L_t = T_t - T_t * Q_t * S_tilde^T * F_t^{-1} * S_tilde
        r_{t-1} = S_tilde^T * F_t^{-1} * v_t + L_t^T * r_t
        N_{t-1} = S_tilde^T * F_t^{-1} * S_tilde + L_t^T * N_t * L_t
        hat{x_t} = b_t + Q_t * r_{t-1}
        V_t = Q_t - Q_t * N_{t-1} * Q_t

    The input b/Q must be the *predicted* states saved by kalmanfilter (matching its b_kal/Q_kal buffers).

    The state dimension is fixed at dim_state = ntmax+(p+1)*J (as in kalmanfilter),
    layout [gamma(ntmax), alpha_{t+p},...,alpha_t] -- the gamma slots fill ntmax,
    only their first nt entries are observed at each time (selected by S_tilde). With a fixed nt, ntmax==nt, equivalent to the per-time-point dimension.

    Extraction:
        gammahat_t      = bthat[0:nt]
        alphahat_t      = bthat[ntmax+p*J : ntmax+(p+1)*J]
        Gammahat_t      = Vt[0:nt, 0:nt]                (stored in the (t-1)*ntmax block)
        Sigmahat_t      = Vt[last J rows, last J columns]
        Vhat_t          = Vt[last J rows, ntmax : ntmax+(p+1)*J]
        covGammaAlpha_t = Vt[last J rows, 0:nt]

    Paper Eq(22-28)
    """
    n = len(ni)
    J = Theta0.shape[1]
    p = T_base.shape[0] // J - 1
    ntmax = int(np.max(ni))
    total_n = int(np.sum(ni))

    gammahat = np.zeros(total_n)
    Gammahat = np.zeros((n * ntmax, ntmax))  # Gammahat (ntmax*n, ntmax) is stored in blocks
    alphahat = np.zeros(J * n)
    Sigmahat = np.zeros((J * n, J))
    Vhat = np.zeros((J * n, (p + 1) * J))
    covGammaAlpha = np.zeros((J * n, ntmax))

    # r/N buffers (rt_store/Nt_store, size ntmax+(p+1)*J)
    dim_state = ntmax + (p + 1) * J
    rt_store = np.zeros(dim_state)
    Nt_store = np.zeros((dim_state, dim_state))

    count = total_n

    for t in range(n - 1, -1, -1):
        nt = int(ni[t])

        # Extract from the storage (predicted state, dimension fixed at dim_state)
        bt = b[t]
        Qt = Q[t]
        invFt = invF[t]
        vt = v[t]

        # S_tilde = [I_nt, 0_{(nt, dim_state-nt)}] -- only the first nt gamma slots are observed
        S_tilde = np.hstack([np.eye(nt), np.zeros((nt, dim_state - nt))])

        # T_t (same as kalmanfilter, dimension fixed at dim_state)
        Bt = B[int(np.sum(ni[:t])):int(np.sum(ni[:t + 1]))]
        BtTheta0 = Bt @ Theta0
        BtTheta0_padded = np.hstack([np.zeros((nt, p * J)), BtTheta0])
        T_t_upper = BtTheta0_padded @ T_base
        T_t_upper_padded = np.vstack([T_t_upper, np.zeros((ntmax - nt, (p + 1) * J))])
        T_t = np.vstack([
            np.hstack([np.zeros((ntmax, ntmax)), T_t_upper_padded]),
            np.hstack([np.zeros(((p + 1) * J, ntmax)), T_base])
        ])

        # Read rt/Nt from the buffer (rt_store[:dim_state])
        rt = rt_store[:dim_state].copy()
        Nt = Nt_store[:dim_state, :dim_state].copy()

        # L_t
        Lt = T_t - T_t @ Qt @ S_tilde.T @ invFt @ S_tilde

        # Backward recursion
        rt1 = S_tilde.T @ invFt @ vt + Lt.T @ rt
        Nt1 = S_tilde.T @ invFt @ S_tilde + Lt.T @ Nt @ Lt

        # Smoothed estimate
        bthat = bt + Qt @ rt1
        Vt = Qt - Qt @ Nt1 @ Qt

        # The alpha block sits at the end of the state (the gamma slots fill ntmax)
        alpha_slice = slice(ntmax + p * J, ntmax + (p + 1) * J)

        # Extract gamma and alpha
        count -= nt
        gammahat[count:count + nt] = bthat[:nt]
        alphahat[t * J:(t + 1) * J] = bthat[alpha_slice]

        # Store the covariance
        Gammahat[t * ntmax:t * ntmax + nt, :nt] = Vt[:nt, :nt]
        Sigmahat[t * J:(t + 1) * J, :] = Vt[alpha_slice, alpha_slice]
        Vhat[t * J:(t + 1) * J, :] = Vt[alpha_slice, ntmax:ntmax + (p + 1) * J]
        covGammaAlpha[t * J:(t + 1) * J, :nt] = Vt[alpha_slice, :nt]

        # Pass to the previous time (written back to the rt_store/Nt_store buffers)
        if t > 0:
            rt_store[:dim_state] = rt1[:dim_state]
            Nt_store[:dim_state, :dim_state] = Nt1[:dim_state, :dim_state]

    return {
        'gammahat': gammahat,
        'Gammahat': Gammahat,
        'alphahat': alphahat,
        'Sigmahat': Sigmahat,
        'Vhat': Vhat,
        'covGammaAlpha': covGammaAlpha
    }


def EMalgorithm_LEM(z: np.ndarray, basis: np.ndarray, basismatrix: np.ndarray,
                    P: np.ndarray, Pt: np.ndarray, ni: np.ndarray,
                    gamma0: np.ndarray, HJ0: np.ndarray,
                    thetamu0: np.ndarray, thetanu0: np.ndarray,
                    thetab0: np.ndarray, thetac0: np.ndarray,
                    Theta0: np.ndarray, K0: np.ndarray,
                    sigma20: float,
                    lambmus: float, lambmut: float, lambpc: float,
                    family: str, max_iter: int = 50, tol: float = 1e-4) -> dict:
    """Main LEM EM algorithm

    Corresponds to the reference EMalgorithm() of the LEM path
    Paper Eq(14-28): Laplace approximation + Kalman filter/smoother E-step

    Structure:
    - outer loop: EM iterations
      - E-step inner: Newton-Raphson iterations updating the pseudo-observations
      - Kalman filter + RTS smoothing
      - M-step inner: iterative parameter updates
    """
    sigma2 = sigma20
    K = K0.copy()
    HJ = HJ0.copy()
    Theta = Theta0.copy()
    thetamu, thetanu = thetamu0.copy(), thetanu0.copy()
    thetab, thetac = thetab0.copy(), thetac0.copy()

    n = len(ni)
    J = Theta0.shape[1]
    p = len(K0)
    total_n = int(np.sum(ni))
    nbasis = basis.shape[1]
    ntmax = int(np.max(ni))

    gamma_em = gamma0.copy()

    seq_sigma = []
    seq_criteria = []
    seq_K = []
    seq_HJ = []

    diverged = False
    criteria = 1.0

    # Monitoring trajectory (shared by the monitoring mode and the diagnostics; its cost on the normal path is negligible)
    import time as _time
    _t0 = _time.time()
    _rec = {'sigma0': float(sigma2), 'iter': [], 'sigma': [], 'HJ1': [], 'HJ2': [],
            'K1': [], 'K2': [], 'criteria': [], 'elapsed': []}
    _reason = ''

    for iteration in range(max_iter):
        # Save the state for the convergence test
        gamma_used = gamma_em.copy()
        sigma2_old = sigma2

        # ============================
        # E-step: iterative Laplace approximation
        # ============================
        criteria_e = 1.0
        iter_e = 0

        while iter_e <= 20 and criteria_e > 0.05:
            iter_e += 1
            gamma_old = gamma_em.copy()

            # 1. Newton-Raphson mode update
            x_update, diag_Gamma = Update_Mode(z, gamma_old, family)

            if iteration == 0 and iter_e == 1:
                _dump('x_update', x_update)
                _dump('diagGamma', diag_Gamma)
                _dump('gamma_in', gamma_old)

            # 2. Build the T matrix
            T_base = Tcreate(K, J, p)

            # 3. Kalman filter (b1/Q1 are built inside kalmanfilter with the fixed dim_state)
            filter_result = kalmanfilter(
                x_update, diag_Gamma, basis,
                thetamu, thetanu, thetab, thetac,
                basismatrix, HJ, Theta, T_base, ni, sigma2)

            # 4. RTS smoothing
            smooth_result = statesmooth(
                basis, Theta,
                filter_result['invF'], filter_result['Q'],
                filter_result['b'], filter_result['v'],
                ni, T_base)

            gamma_em = smooth_result['gammahat']
            criteria_e = np.linalg.norm(gamma_em - gamma_old)

            if iteration == 0 and iter_e == 1:
                _dump('gammahat', smooth_result['gammahat'])
                _dump('alphahat', smooth_result['alphahat'])
                _dump('Vhat', smooth_result['Vhat'])
                _dump('Sigmahat', smooth_result['Sigmahat'])
                _dump('covGammaAlpha', smooth_result['covGammaAlpha'])

        # Extract the smoothing result -- clip so that the numerical overflow does not propagate into the M-step
        gammahat_em = np.clip(smooth_result['gammahat'], -1e3, 1e3)
        Gammahat_em = smooth_result['Gammahat']
        alphahat_em = np.clip(smooth_result['alphahat'], -1e3, 1e3)
        Sigmahat_em = smooth_result['Sigmahat']
        Vhat_em = smooth_result['Vhat']
        covGammaAlpha_em = smooth_result['covGammaAlpha']

        # Numerical-divergence guard (after the E-step): stop as soon as the smoothed results are non-finite
        if (not np.all(np.isfinite(gammahat_em)) or not np.all(np.isfinite(alphahat_em))
                or not np.all(np.isfinite(Sigmahat_em)) or not np.all(np.isfinite(Vhat_em))):
            diverged = True
            _reason = 'smooth_nonfinite'
            break

        # ============================
        # M-step: iterative parameter updates
        # ============================
        criteria_m = 1.0
        iter_m = 0

        while iter_m <= 100 and criteria_m > 0.001:
            iter_m += 1
            thetab_m = thetab.copy()
            thetac_m = thetac.copy()

            thetamu = theta_mu_update(gammahat_em, basis, basismatrix,
                                      thetanu, thetab, thetac, Theta, alphahat_em,
                                      P, ni, sigma2, lambmus)
            thetanu = theta_nu_update(gammahat_em, basis, basismatrix,
                                      thetamu, thetab, thetac, Theta, alphahat_em,
                                      Pt, ni, sigma2, lambmut)
            thetac = theta_c_update(gammahat_em, basis, basismatrix,
                                    thetamu, thetanu, thetab, thetac,
                                    Theta, alphahat_em, Pt, ni, sigma2, lambmut,
                                    family=family, use_sphere=False)
            thetab = theta_b_update(gammahat_em, basis, basismatrix,
                                    thetamu, thetanu, thetac,
                                    thetab, Theta, alphahat_em,
                                    P, ni, sigma2, lambmus)

            # Bernoulli LEM: sigma2 is not updated (as in the reference LEM algorithm)
            # Poisson LEM: sigma2 is updated (as in the reference LEM algorithm)
            if family != "bernoulli":
                sigma2 = sigma2_update_lem(gammahat_em, basis, basismatrix,
                                           thetamu, thetanu, thetab, thetac,
                                           Theta, alphahat_em,
                                           Sigmahat_em, Gammahat_em, covGammaAlpha_em,
                                           ni)
                # Poisson divergence trap: positive feedback between sigma2 and HJ (on the same data the reference implementation dies outright
                # because a matrix inverse on a singular argument raises there; the Python safe_solve protects against that failure point,
                # but another subset of seeds walks to the positive-feedback fixed point where sigma2/HJ explode -- the truth is sigma~1,
                # so an estimate above 100 is clear divergence and is flagged diverged for the statistics side to drop (the old convention).
                # Comparison instrumentation: deeply diverged seeds reach sigma 4e5-7e5, normal seeds stay at 0.9-1.3.
                if not np.isfinite(sigma2):
                    diverged = True
                    _reason = 'sigma_nonfinite'
                    break
                if sigma2 > 100.0:
                    if _MONITOR:
                        pass    # monitoring mode: no early stop, keep watching the exploded trajectory (to certify the relative criterion)
                    else:
                        diverged = True
                        _reason = 'sigma_gt_100'
                        break

            Theta_new = Theta_update_lem(gammahat_em, basis, basismatrix,
                                         thetamu, thetanu, thetab, thetac,
                                         Theta, alphahat_em,
                                         Sigmahat_em, covGammaAlpha_em,
                                         P, ni, sigma2, lambpc)

            # K and HJ updates (LEM version, using Vhat)
            for j in range(J):
                Dhat = np.zeros((p + 1, p + 1))
                for m in range(1, p + 2):
                    for n_idx in range(1, p + 2):
                        Dhat[m - 1, n_idx - 1] = D_elem_vhat(
                            m, n_idx, j + 1, n, alphahat_em, Vhat_em)
                        if m == 1 and n_idx != 1:
                            Dhat[m - 1, n_idx - 1] = -Dhat[m - 1, n_idx - 1]
                        if m != 1 and n_idx == 1:
                            Dhat[m - 1, n_idx - 1] = -Dhat[m - 1, n_idx - 1]
                K_tilde = np.ones(p + 1)
                K_tilde[1:] = K
                S_j = K_tilde @ Dhat @ K_tilde
                HJ[j, j] = max(S_j / n, 1e-6)

            np.fill_diagonal(HJ, np.maximum(np.diag(HJ), 1e-6))
            Dphat = np.zeros((p, p))
            dhat = np.zeros(p)
            for j in range(J):
                Dphat += Dhat_p_vhat(j + 1, n, p, alphahat_em, Vhat_em) / HJ[j, j]
                dhat += dhat_j_vhat(j + 1, n, p, alphahat_em, Vhat_em) / HJ[j, j]
            try:
                # Diagnostic: the raw condition number of Dphat -- a matrix inverse throws on a numerically singular matrix
                # (and such a seed is then discarded); Python reproduces that rejection semantics with the condition number.
                try:
                    _c = float(np.linalg.cond(Dphat))
                    _DIAG_COND_DPHAT.append(_c)
                except Exception:
                    pass
                K_new = safe_solve(Dphat, dhat)
                # Reference solution step:
                #   K_em = inv(Dphat_em) * dhat_em  -- without any stationarity check.
                # A complex-root AR(2) solution (e.g. K=(1.42,-0.6), root modulus 0.775) is stationary yet has |K1|>1,
                # which is exactly the shape of the old LEM K1 median of 1.42. The previous |K|<1 check rejected
                # such legitimate solutions, K got stuck at 0.97 -> the alpha dynamics were wrong -> HJ2 collapsed
                # (pilot: 52/100 seeds with HJ2<0.01). Numerical blow-ups are covered by the diverged detection
                # (equivalent to the reference implementation discarding the failed seed; 93/100 rows in the old archive).
                K = K_new
            except Exception:
                pass

            # Orthonormal normalisation of Theta and HJ
            Thetatilde = Theta_new.copy()
            np.fill_diagonal(HJ, np.maximum(np.diag(HJ), 1e-6))
            M_mat = Theta_new @ HJ @ Theta_new.T
            # Force symmetry
            M_mat = 0.5 * (M_mat + M_mat.T)
            try:
                eigvals, eigvecs = np.linalg.eigh(M_mat)
            except np.linalg.LinAlgError:
                M_reg = M_mat + 1e-6 * np.eye(nbasis)
                eigvals, eigvecs = np.linalg.eigh(M_reg)
            # Take the J largest eigenvalues and order them descending with the reference flip semantics (HJ[0]=largest):
            # the ascending eigen-order is reversed for both the eigenvalues and the columns of the eigenvectors.
            # Python previously skipped the flip (ascending order) -> the HJ components and Theta columns were swapped (the same bug as in VEM).
            idx_top = np.argsort(eigvals)[-J:][::-1]
            HJ = np.diag(np.maximum(eigvals[idx_top], 1e-6))
            Theta_new = eigvecs[:, idx_top]

            # Alpha transformation
            try:
                trans_alpha = Theta_new.T @ Thetatilde
            except ValueError:
                trans_alpha = np.eye(J)
            for t in range(n):
                alphahat_em[t * J:(t + 1) * J] = trans_alpha @ alphahat_em[t * J:(t + 1) * J]

            Theta = Theta_new

            # Numerical-divergence guard (inside the M-step): stop when HJ/Theta explode
            if (not np.all(np.isfinite(Theta)) or not np.all(np.isfinite(HJ))
                    or np.max(np.abs(HJ)) > 1e12):
                diverged = True
                _reason = 'param_nonfinite_or_hj_blowup'
                break

            c1 = np.linalg.norm(thetab_m - thetab) / max(np.linalg.norm(thetab_m), 1e-10)
            c2 = np.linalg.norm(thetac_m - thetac) / max(np.linalg.norm(thetac_m), 1e-10)
            criteria_m = max(c1, c2)

        if diverged:
            break

        # ============================
        # EM convergence test
        # ============================
        criteria = np.linalg.norm(gamma_used - gamma_em) / max(np.linalg.norm(gamma_used), 1e-10)

        seq_sigma.append(sigma2)
        seq_K.append(K.copy())
        seq_HJ.append(HJ.copy())
        seq_criteria.append(criteria)

        _rec['iter'].append(iteration + 1)
        _rec['sigma'].append(float(sigma2))
        _rec['HJ1'].append(float(HJ[0, 0]))
        _rec['HJ2'].append(float(HJ[1, 1]))
        _rec['K1'].append(float(K[0]))
        _rec['K2'].append(float(K[1]))
        _rec['criteria'].append(float(criteria))
        _rec['elapsed'].append(_time.time() - _t0)
        if _WALLCAP > 0 and _time.time() - _t0 > _WALLCAP:
            _reason = _reason or 'wallcap'
            break

        if criteria < tol:
            _reason = 'converged'
            break

    return {
        'sigma': sigma2, 'thetamu': thetamu, 'thetanu': thetanu,
        'thetab': thetab, 'thetac': thetac, 'K': K, 'HJ': HJ,
        'Theta': Theta, 'alphahat': alphahat_em, 'gammahat': gammahat_em,
        'Sigmahat': Sigmahat_em, 'Gammahat': Gammahat_em,
        'covGammaAlpha': covGammaAlpha_em, 'Vhat': Vhat_em,
        'iter': iteration + 1, 'seq_sigma': seq_sigma,
        'seq_K': seq_K, 'seq_HJ': seq_HJ, 'seq_criteria': seq_criteria,
        'converged': (criteria < tol) and not diverged,
        'final_criteria': seq_criteria[-1] if seq_criteria else 1.0,
        'diverged': diverged,
        'monitor': {'reason': _reason or ('diverged' if diverged else 'maxiter'),
                    **{k: np.array(v) for k, v in _rec.items()}},
    }
