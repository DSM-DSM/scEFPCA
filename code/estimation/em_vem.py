"""
VEM (Variational EM) -- E-step + main loop
==========================================
Pure-Python implementation of the VEM path (Bernoulli and Poisson share this code).

Contains:
- update_gamma_vem: CAVI update of the gamma posterior
- update_alpha_vem: CAVI update of the alpha posterior
- EMalgorithm_VEM: the VEM main loop (E-step CAVI with ELBO + iterative M-step)

Paper Eq(29-44): variational-inference E-step
"""

import numpy as np
from em_core import (b_prime, b_prime_prime, sub_matrix, sub_vector,
                       theta_mu_update, theta_nu_update, theta_b_update, theta_c_update,
                       sigma2_update_vem, Theta_update_vem,
                       D_elem_vem, Dhat_p_vem, dhat_j, flip_m, flip_v, safe_solve,
                       ar_stationary)


def update_gamma_vem(mean_gamma: np.ndarray, var_gamma: np.ndarray,
                     mean_alpha: np.ndarray,
                     main_effect: np.ndarray, BThetaC: np.ndarray,
                     Bthetaj: np.ndarray, z: np.ndarray,
                     sigma2: float, ni: np.ndarray, n: int,
                     family: str) -> tuple:
    """VEM E-step: update the mean and the variance of gamma
    Corresponds to the reference update_gamma()
    Paper Eq(29-33)

    Formula:
        var_new = 1 / (1/sigma2 + b''(mean_gamma))
        mean_new = var_new * ( (main_effect + BThetaC + Btheta_j^T*alpha_mean)/sigma2
                              + b''(mean_gamma)*mean_gamma + z - b'(mean_gamma) )
    """
    J = Bthetaj.shape[1]
    mbpp = b_prime_prime(mean_gamma, family)
    mbp = b_prime(mean_gamma, family)

    var_new = 1.0 / (1.0 / sigma2 + mbpp)
    mean_new = np.zeros_like(mean_gamma)
    count = 0

    for tau in range(n):
        for _ in range(int(ni[tau])):
            temp2_val = Bthetaj[count:count + 1, :] @ mean_alpha[tau * J:(tau + 1) * J]
            temp3 = temp2_val[0] + BThetaC[count] + main_effect[count]
            temp4 = (temp3 / sigma2 + mbpp[count] * mean_gamma[count] +
                     z[count] - mbp[count])
            mean_new[count] = temp4 * var_new[count]
            count += 1

    return mean_new, var_new


def update_alpha_vem(mean_alpha: np.ndarray, var_alpha: np.ndarray,
                     mean_gamma: np.ndarray,
                     main_effect: np.ndarray, BThetaC: np.ndarray,
                     Bthetaj: np.ndarray,
                     sigma2: float, ni: np.ndarray, n: int,
                     K: np.ndarray, diagHJ: np.ndarray) -> tuple:
    """VEM E-step: update the mean and the variance of alpha

    Exact boundary truncation; the precision and mean equations are eqn:varphi and
    eqn:omega of the supplementary material.

    The AR part is truncated to the equations that really exist:
        lo = max(1, p+1-w)   lowest lag of the future equations (earlier equations do not exist when t'<p)
        hi = min(p, n-w)     highest lag of the future equations (later equations do not exist when t'>n-p)
    For the own conditional equation (b) part (only when w>=p+1) the forward sum runs over the full range l=1..p (the paper's I{t'>=p+1} term).

    2026-10-05 (R8-04 option A + R9-01): previously the reference two-branch form was reproduced literally, with the "=+" assignment-overwrite
    bug, l starting at 1 (no lower truncation) and no upper truncation; it is now an exact [lo, hi] truncated accumulation
    that agrees term by term with the unified formula of the paper. The zero-padding convention is no longer needed (all indices fall in [1, n]).
    """
    J = Bthetaj.shape[1]
    p = len(K)

    mean_alpha_padded = np.concatenate([mean_alpha, np.zeros(J * p)])  # zero-pad at the end

    var_new = np.zeros_like(var_alpha)
    mean_new = np.zeros_like(mean_alpha)

    for w in range(1, n + 1):
        idx_w = slice(int(np.sum(ni[:w - 1])), int(np.sum(ni[:w])))
        Btj_part = Bthetaj[idx_w]
        mg_part = mean_gamma[idx_w]
        BTC_part = BThetaC[idx_w]
        ME_part = main_effect[idx_w]

        lo = max(1, p + 1 - w)      # lowest lag of the future equations
        hi = min(p, n - w)          # highest lag of the future equations (upper truncation)
        k_sq_hi = sum(K[e] ** 2 for e in range(lo - 1, hi))

        for l in range(J):
            Bthetal = Btj_part[:, l]
            temp2_val = np.sum(Bthetal ** 2)
            # Precision: own-conditional indicator + sum of k_l^2 over the future equations that really exist (paper eqn:varphi)
            temp3 = temp2_val / sigma2 + ((1.0 if w >= p + 1 else 0.0) + k_sq_hi) / diagHJ[l]
            var_new[(w - 1) * J + l] = 1.0 / temp3

            alpha_cur = mean_alpha[(w - 1) * J:(w) * J]
            temp4 = (mg_part - ME_part - BTC_part -
                     Btj_part @ alpha_cur +
                     mean_alpha[(w - 1) * J + l] * Bthetal)
            first = np.dot(Bthetal, temp4) / sigma2

            # AR part -- exact truncation:
            #   forward linear term of the own conditional equation (w>=p+1, full sum over l=1..p) = the paper's I{t'>=p+1}sum term
            #   backward linear term of the future equations + cross terms (l=lo..hi, m=1..p, m!=l)
            temp_k = 0.0
            if w >= p + 1:
                for i_idx in range(p):
                    temp_k += K[i_idx] * mean_alpha_padded[(w - i_idx - 2) * J + l]
            for i_idx in range(lo - 1, hi):
                ki = K[i_idx]
                temp_k += ki * mean_alpha_padded[(w + i_idx) * J + l]
                for j_idx in range(p):
                    if j_idx != i_idx:
                        temp_k -= ki * K[j_idx] * mean_alpha_padded[(w - j_idx + i_idx - 1) * J + l]
            second = temp_k / diagHJ[l]
            mean_new[(w - 1) * J + l] = (first + second) / temp3

    return mean_new, var_new


def EMalgorithm_VEM(z: np.ndarray, basis: np.ndarray, basismatrix: np.ndarray,
                    P: np.ndarray, Pt: np.ndarray, ni: np.ndarray,
                    gamma0: np.ndarray, HJ0: np.ndarray,
                    thetamu0: np.ndarray, thetanu0: np.ndarray,
                    thetab0: np.ndarray, thetac0: np.ndarray,
                    Theta0: np.ndarray, K0: np.ndarray,
                    sigma20: float,
                    lambmus: float, lambmut: float, lambpc: float,
                    family: str, max_iter: int = 50, tol: float = 1e-4) -> dict:
    """Main VEM EM algorithm
    Corresponds to the reference EMalgorithm() of the VEM path

    Structure:
    - outer loop: EM iterations (until max_iter or convergence)
      - E-step: iterative CAVI (until the ELBO converges)
      - M-step: iterative parameter updates (until convergence)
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

    mean_gamma = gamma0.copy()
    var_gamma = np.ones(total_n)
    mean_alpha = np.zeros(J * n)
    var_alpha = np.ones(J * n)

    seq_sigma = []
    seq_criteria = []
    seq_K = []
    seq_HJ = []
    seq_estep = []       # number of E-step iterations of each outer round (diagnostic: the reference should always use 2 under Poisson)
    seq_elbo = []        # final ELBO of the E-step of each outer round (diagnostic: it should be strongly negative under Poisson)

    diverged = False
    criteria = 1.0

    for iteration in range(max_iter):
        # Keep the previous parameters for the convergence test
        thetab_old = thetab.copy()
        thetac_old = thetac.copy()
        Theta_old = Theta.copy()

        # ============================
        # E-step: iterative CAVI (ELBO convergence)
        # Reproduces the reference E-step convergence test:
        #   ELBO_Estep starts at 1.0; criteria = |ELBO-ELBO_old|/ELBO_old with no guard.
        # Under Poisson the ELBO is always strongly negative (about -N, N=sum(ni)), so from the second iteration on the denominator is negative
        # -> criteria is negative -> while(criteria > 0.005) exits at once, so the E-step really iterates only twice.
        # Python previously added an elbo_old>0 guard and an initial value of 0.0, which ran the full 100 E-step iterations
        # and over-iterated mean_gamma/mean_alpha (diverging from the reference).
        # ============================
        criteria_e = 1.0
        iter_e = 0
        elbo = 1.0

        while iter_e <= 100 and criteria_e > 0.005:
            elbo_old = elbo
            iter_e += 1

            # Build MainEffect, BThetaC, Bthetaj
            MainEffect = np.zeros(total_n)
            BThetaC = np.zeros(total_n)
            offset = 0
            for i in range(n):
                n_i = int(ni[i])
                idx = slice(offset, offset + n_i)
                # MainEffect = B*theta_mu + nu(t)  (paper Eq(3))
                MainEffect[idx] = (basis[idx] @ thetamu +
                                   np.full(n_i, float(basismatrix[i] @ thetanu)))
                # BThetaC = B*theta_b * (c_t^T * theta_c)  (paper Eq(3))
                BThetaC[idx] = (basis[idx] @ thetab) * float(basismatrix[i] @ thetac)
                offset += n_i

            # Bthetaj: basis is already stacked as (total_n, nb), so this directly gives (total_n, J)
            Bthetaj = basis @ Theta

            # CAVI update of gamma
            mean_gamma, var_gamma = update_gamma_vem(
                mean_gamma, var_gamma, mean_alpha,
                MainEffect, BThetaC, Bthetaj, z,
                sigma2, ni, n, family)

            # CAVI update of alpha
            mean_alpha, var_alpha = update_alpha_vem(
                mean_alpha, var_alpha, mean_gamma,
                MainEffect, BThetaC, Bthetaj,
                sigma2, ni, n, K, np.diag(HJ))

            # Compute the ELBO (paper Eq(44))
            # E[log p(z|gamma)] -- matching the reference ELBO terms:
            # both families use the Jaakkola-Jordan style approximation 0.5x+0.125x^2+0.125v.
            # (the same rough expression is used for Poisson as well; the ELBO only affects the number of E-step iterations;
            #  Python previously used the "exact" exp(m+v/2) form for Poisson, so the E-step stopped at a different point)
            Elogpgaz = np.dot(z, mean_gamma) - np.sum(
                0.5 * mean_gamma + 0.125 * mean_gamma**2 + 0.125 * var_gamma)

            # E[log p(gamma|alpha,...)]
            Bthetan = np.zeros(total_n)
            Bthetas = np.zeros(total_n)
            offset = 0
            for i in range(n):
                n_i = int(ni[i])
                idx = slice(offset, offset + n_i)
                Btj_i = Bthetaj[idx]
                Bthetan[idx] = Btj_i @ mean_alpha[i * J:(i + 1) * J]
                Bthetas[idx] = (Btj_i ** 2) @ var_alpha[i * J:(i + 1) * J]
                offset += n_i
            Eloggamma_part = ((mean_gamma - MainEffect - BThetaC - Bthetan)**2 +
                             var_gamma + Bthetas)
            Eloggamma = 0.5 * np.sum(ni) * np.log(sigma2) + np.sum(Eloggamma_part) / (2 * sigma2)

            # E[log p(alpha)] -- 2026-10-05 (R9-01) also fixes the same "=+" overwrite on the monitoring side:
            # temp3_em/temp4_em now accumulate (previously only the contribution of the last lag was kept).
            Elogalpha1 = 0.0
            for t in range(p, n):
                for j in range(J):
                    temp3_em = 0.0
                    temp4_em = 0.0
                    for i in range(p):
                        temp3_em += K[i] * mean_alpha[(t - i - 1) * J + j]
                        temp4_em += K[i]**2 * var_alpha[(t - i - 1) * J + j]
                    temp2_em = ((mean_alpha[t * J + j] - temp3_em)**2 +
                               var_alpha[t * J + j] + temp4_em)
                    Elogalpha1 += temp2_em / (2 * HJ[j, j])
            Elogalpha2 = 0.5 * (n - p) * np.sum(np.log(np.diag(HJ)))
            Elogalpha = Elogalpha2 + Elogalpha1

            elbo = Elogpgaz - Eloggamma - Elogalpha

            # The unguarded division of the reference algorithm: with a negative ELBO the denominator is negative -> criteria is negative -> exit.
            # Kept unchanged to match the reference number of E-step iterations; it only falls back when the denominator is exactly 0 (there that case gives inf/NaN
            # and the loop exits as well, same behaviour).
            criteria_e = (np.abs(elbo - elbo_old) / elbo_old if elbo_old != 0.0
                          else 1.0)

        seq_estep.append(iter_e)
        seq_elbo.append(elbo)

        # Numerical-divergence guard (after the E-step): stop as soon as mean_gamma/mean_alpha leave a sensible range.
        # In a normal simulation |alpha| is O(1-10); the 1e8 threshold is far from any legal value and only catches exploded trajectories
        # (a silent divergence with alpha ~ 1e26 once produced TMIAE garbage of order 1e24).
        if (not np.all(np.isfinite(mean_gamma)) or not np.all(np.isfinite(mean_alpha))
                or np.max(np.abs(mean_alpha)) > 1e8):
            diverged = True
            break

        # ============================
        # M-step: iterative parameter updates
        # ============================
        criteria_m = 1.0
        iter_m = 0

        while iter_m <= 100 and criteria_m > 0.005:   # tolerance 0.005 (reference)
            iter_m += 1
            thetab_m = thetab.copy()
            thetac_m = thetac.copy()

            thetamu = theta_mu_update(mean_gamma, basis, basismatrix,
                                      thetanu, thetab, thetac, Theta, mean_alpha,
                                      P, ni, sigma2, lambmus)
            thetanu = theta_nu_update(mean_gamma, basis, basismatrix,
                                      thetamu, thetab, thetac, Theta, mean_alpha,
                                      Pt, ni, sigma2, lambmut)
            # The M-step update order matches the reference:
            # thetac first (with the old thetab), then thetab (with the new thetac).
            # Python previously updated b before c, which diverged from the reference convergence path.
            thetac = theta_c_update(mean_gamma, basis, basismatrix,
                                    thetamu, thetanu, thetab, thetac,
                                    Theta, mean_alpha, Pt, ni, sigma2, lambmut,
                                    family=family, use_sphere=False)
            thetab = theta_b_update(mean_gamma, basis, basismatrix,
                                    thetamu, thetanu, thetac,
                                    thetab, Theta, mean_alpha, P, ni, sigma2, lambmus)
            Theta_new = Theta_update_vem(mean_gamma, basis, basismatrix,
                                         thetamu, thetanu, thetab, thetac,
                                         Theta, mean_alpha, var_alpha,
                                         P, ni, sigma2, lambpc)
            # Bernoulli VEM: sigma2 is not updated (as in the reference VEM algorithm)
            # Poisson VEM: sigma2 is updated (as in the reference VEM algorithm)
            if family != "bernoulli":
                sigma2 = sigma2_update_vem(mean_gamma, basis, basismatrix,
                                           thetamu, thetanu, thetab, thetac,
                                           Theta, mean_alpha, var_alpha, var_gamma, ni)

            # K and HJ updates (using the proper D_elem/Dhat_p/dhat_j structure)
            # 1. update HJ (no normalisation; the D elements carry the mean-field var_alpha diagonal correction -- the paper's E[D_j])
            for j in range(J):
                Dhat = np.zeros((p + 1, p + 1))
                for m in range(1, p + 2):
                    for n_idx in range(1, p + 2):
                        Dhat[m - 1, n_idx - 1] = D_elem_vem(m, n_idx, j + 1, n, p,
                                                             mean_alpha, var_alpha)
                        if m == 1 and n_idx != 1:
                            Dhat[m - 1, n_idx - 1] = -Dhat[m - 1, n_idx - 1]
                        if m != 1 and n_idx == 1:
                            Dhat[m - 1, n_idx - 1] = -Dhat[m - 1, n_idx - 1]
                K_tilde = np.ones(p + 1)
                K_tilde[1:] = K
                S_j = K_tilde @ Dhat @ K_tilde
                HJ[j, j] = max(S_j / n, 1e-6)  # guarantee that the HJ diagonal entries are strictly positive

            # 2. update K (the AR coefficients)
            Dphat = np.zeros((p, p))
            dhat = np.zeros(p)
            for j in range(J):
                Dphat += Dhat_p_vem(j + 1, n, p, mean_alpha, var_alpha) / HJ[j, j]
                dhat += dhat_j(j + 1, n, p, mean_alpha) / HJ[j, j]
            try:
                K_new = safe_solve(Dphat, dhat)
                # Update only when the new solution is numerically sensible and the AR process is stationary.
                # |K_i|<1 coefficient by coefficient does not guarantee a stationary AR(p) (e.g. AR(2) K=[0.95,0.5]
                # has K1+K2>1, close to a unit root); a non-stationary K makes the AR prior in the alpha update
                # nearly singular -> mean_alpha/HJ blow up, hence the companion-matrix eigenvalue check.
                if np.all(np.abs(K_new) < 1.0) and ar_stationary(K_new):
                    K = K_new
            except Exception:
                pass  # keep the K of the previous round, do not clip pointlessly

            # Orthonormal normalisation of Theta and HJ (paper Eq(60))
            nbasis = Theta_new.shape[0]
            Thetatilde = Theta_new.copy()
            # Numerical safety: make the HJ diagonal positive
            np.fill_diagonal(HJ, np.maximum(np.diag(HJ), 1e-6))
            M_mat = Theta_new @ HJ @ Theta_new.T
            # Force symmetry (removes the asymmetry caused by floating-point error)
            M_mat = 0.5 * (M_mat + M_mat.T)
            try:
                eigvals, eigvecs = np.linalg.eigh(M_mat)
            except np.linalg.LinAlgError:
                # fallback: retry with ridge regularisation instead of returning a meaningless identity matrix
                M_reg = M_mat + 1e-6 * np.eye(nbasis)
                eigvals, eigvecs = np.linalg.eigh(M_reg)
            # Take the eigenvectors of the J largest eigenvalues and order them descending with the reference flip semantics:
            # The reference sorts ascending and then reverses both the eigenvalues and the eigenvector columns -> HJ[0] is the largest eigenvalue and the Theta columns
            # correspond to it one to one.
            # Python previously skipped the flip (ascending order), so HJ[0] was the smallest of the J largest -> the HJ1/HJ2 components
            # were swapped and the downstream variance decomposition over K/sigma/HJ was misplaced (one root cause of the 2x Poisson bias).
            idx_top = np.argsort(eigvals)[-J:][::-1]
            HJ = np.diag(np.maximum(eigvals[idx_top], 1e-6))
            Theta_new = eigvecs[:, idx_top]

            # Alpha transformation (matching the reference trans_alpha)
            try:
                trans_alpha = Theta_new.T @ Thetatilde
            except ValueError:
                trans_alpha = np.eye(J)
            for t in range(n):
                mean_alpha[t * J:(t + 1) * J] = trans_alpha @ mean_alpha[t * J:(t + 1) * J]

            Theta = Theta_new

            # Numerical-divergence guard (inside the M-step): stop when the HJ eigenvalues or Theta explode.
            # In a normal simulation HJ is O(0.01-10) and the Theta columns are orthonormal; the threshold only catches exploded trajectories.
            if (not np.all(np.isfinite(Theta)) or not np.all(np.isfinite(HJ))
                    or np.max(np.abs(HJ)) > 1e12):
                diverged = True
                break

            c1 = np.linalg.norm(thetab_m - thetab) / max(np.linalg.norm(thetab_m), 1e-10)
            c2 = np.linalg.norm(thetac_m - thetac) / max(np.linalg.norm(thetac_m), 1e-10)
            criteria_m = max(c1, c2)

        if diverged:
            break

        # ============================
        # EM convergence test -- reproduces the reference semantics:
        # criteria0(2) = norm(Theta_old - Theta_old)/norm(Theta_old) is an always-zero term (the Theta change subtracts itself)
        # (it subtracts itself), which is equivalent to a criterion with the relative change of thetab/thetac only.
        # Python used to "fix" this into a genuine Theta term plus tol=1e-4, so it hit the 50-round cap without converging and kept
        # iterating along the variance-absorption direction (dragging sigma down); the earlier stop at tol=0.005 is
        # part of why its results are normal.
        # ============================
        c1 = np.linalg.norm(thetab_old - thetab) / max(np.linalg.norm(thetab_old), 1e-10)
        c2 = np.linalg.norm(thetac_old - thetac) / max(np.linalg.norm(thetac_old), 1e-10)
        criteria = max(c1, c2)

        seq_sigma.append(sigma2)
        seq_K.append(K.copy())
        seq_HJ.append(HJ.copy())
        seq_criteria.append(criteria)

        if criteria < tol:
            break

    return {
        'sigma': sigma2, 'thetamu': thetamu, 'thetanu': thetanu,
        'thetab': thetab, 'thetac': thetac, 'K': K, 'HJ': HJ,
        'Theta': Theta, 'alphahat': mean_alpha, 'gammahat': mean_gamma,
        'var_alpha': var_alpha, 'var_gamma': var_gamma,
        'iter': iteration + 1, 'seq_sigma': seq_sigma,
        'seq_K': seq_K, 'seq_HJ': seq_HJ, 'seq_criteria': seq_criteria,
        'seq_estep': seq_estep, 'seq_elbo': seq_elbo,
        'converged': (criteria < tol) and not diverged,
        'final_criteria': seq_criteria[-1] if seq_criteria else 1.0,
        'diverged': diverged,
    }
