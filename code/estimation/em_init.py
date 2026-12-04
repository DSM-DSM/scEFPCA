"""
EM initialisation module
========================
Pure-Python implementation of the initialisation step EMinit().

Contains:
- theta_mu_init, theta_nu_init, theta_b_init, theta_c_init
- EMinit: the iterative initialisation loop

Paper reference: Shen et al. (JASA) Section 4
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from em_core import (sub_vector, theta_mu_update, theta_nu_update,
                       theta_b_update, theta_c_update, optim_sphere,
                       safe_solve)


def theta_mu_init(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                  theta_nu: np.ndarray, thetab: np.ndarray, thetac: np.ndarray,
                  ni: np.ndarray, Ps: np.ndarray, lbd: float) -> np.ndarray:
    """Initial estimate of theta_mu (without the FPC part)"""
    n_t = len(ni)
    nb = B_t.shape[1]
    temp = np.zeros(nb)
    temp2 = np.zeros((nb, nb))
    offset = 0

    for t in range(n_t):
        n_i = int(ni[t])
        idx = slice(offset, offset + n_i)
        gammat = gamma_t[idx]
        Bt = B_t[idx]
        ct = c_t[t:t + 1]

        ct_dot_tnu = (ct @ theta_nu).item()
        ct_dot_tc = (ct @ thetac).item()
        residual = (gammat - np.full(n_i, ct_dot_tnu) -
                   ct_dot_tc * Bt @ thetab)
        temp += Bt.T @ residual
        temp2 += Bt.T @ Bt
        offset += n_i

    A = temp2 + lbd * Ps
    A += 1e-8 * np.eye(nb)
    return safe_solve(A, temp)


def theta_nu_init(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                  theta_mu: np.ndarray, thetab: np.ndarray, thetac: np.ndarray,
                  ni: np.ndarray, Pt: np.ndarray, lbd: float) -> np.ndarray:
    """Initial estimate of theta_nu (without the FPC part)"""
    n_t = len(ni)
    nc = c_t.shape[1]
    temp = np.zeros(nc)
    temp2 = np.zeros((nc, nc))
    offset = 0

    for t in range(n_t):
        n_i = int(ni[t])
        idx = slice(offset, offset + n_i)
        gammat = gamma_t[idx]
        Bt = B_t[idx]
        ct = c_t[t:t + 1]

        ct_dot_tc = (ct @ thetac).item()
        residual = gammat - Bt @ theta_mu - ct_dot_tc * Bt @ thetab
        temp += ct.T.ravel() * np.sum(residual)
        temp2 += n_i * ct.T @ ct
        offset += n_i

    A = temp2 + lbd * Pt
    A += 1e-8 * np.eye(nc)
    return safe_solve(A, temp)


def theta_b_init(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                 theta_mu: np.ndarray, theta_nu: np.ndarray,
                 thetab0: np.ndarray, theta_c: np.ndarray,
                 ni: np.ndarray, Ps: np.ndarray, lbd: float) -> np.ndarray:
    """Initial estimate of theta_b (sphere constraint, without the FPC part)"""
    n_t = len(ni)
    nb = B_t.shape[1]
    temp = np.zeros(nb)
    temp2 = np.zeros((nb, nb))
    offset = 0

    for t in range(n_t):
        n_i = int(ni[t])
        idx = slice(offset, offset + n_i)
        gammat = gamma_t[idx]
        Bt = B_t[idx]
        ct = c_t[t:t + 1]

        ct_dot_tnu = (ct @ theta_nu).item()
        ct_dot_tc = (ct @ theta_c).item()
        residual = gammat - Bt @ theta_mu - np.full(n_i, ct_dot_tnu)
        temp += ct_dot_tc * Bt.T @ residual
        temp2 += (ct_dot_tc ** 2) * Bt.T @ Bt
        offset += n_i

    A = temp2 + lbd * Ps
    # ridge: the null space of P/Pt (the constant and linear terms; r=1 penalises only second order and above) keeps lambda*P singular,
    # so raising lambda does not help; eps*I is required to obtain numerical identifiability along the null space.
    A = A + 1e-8 * np.eye(A.shape[0])
    m_t = safe_solve(A, temp)
    return optim_sphere(thetab0, m_t, A)


def theta_c_init(gamma_t: np.ndarray, B_t: np.ndarray, c_t: np.ndarray,
                 theta_mu: np.ndarray, theta_nu: np.ndarray, theta_b: np.ndarray,
                 thetac0: np.ndarray, ni: np.ndarray,
                 Pt: np.ndarray, lbd: float) -> np.ndarray:
    """Initial estimate of theta_c (without the FPC part)"""
    n_t = len(ni)
    nc = c_t.shape[1]
    temp = np.zeros(nc)
    temp2 = np.zeros((nc, nc))
    offset = 0

    for t in range(n_t):
        n_i = int(ni[t])
        idx = slice(offset, offset + n_i)
        gammat = gamma_t[idx]
        Bt = B_t[idx]
        ct = c_t[t:t + 1]

        ct_dot_tnu = (ct @ theta_nu).item()
        theta_b_c = (Bt @ theta_b).reshape(-1, 1) @ ct
        residual = gammat - Bt @ theta_mu - np.full(n_i, ct_dot_tnu)
        temp += theta_b_c.T @ residual
        temp2 += theta_b_c.T @ theta_b_c
        offset += n_i

    A = temp2 + lbd * Pt
    # ridge: same as theta_b_init -- the null space of Pt keeps lambda*Pt singular, so eps*I is required.
    A = A + 1e-8 * np.eye(A.shape[0])
    m_t = safe_solve(A, temp)
    return m_t


def EMinit(gamma0: np.ndarray, basis: np.ndarray, basismatrix: np.ndarray,
           ni: np.ndarray, thetamu0: np.ndarray, thetanu0: np.ndarray,
           thetab0: np.ndarray, thetac0: np.ndarray,
           P: np.ndarray, Pt: np.ndarray,
           lambdab: float, lambdac: float, max_iter: int = 100) -> dict:
    """EM initialisation -- iteratively updates the mean parameters

    Corresponds to the reference EMinit()
    """
    thetamu, thetanu = thetamu0.copy(), thetanu0.copy()
    thetab, thetac = thetab0.copy(), thetac0.copy()

    for _ in range(max_iter):
        mu_old, nu_old, b_old, c_old = thetamu.copy(), thetanu.copy(), thetab.copy(), thetac.copy()

        thetamu = theta_mu_init(gamma0, basis, basismatrix,
                                thetanu, thetab, thetac, ni, P, lambdab)
        thetanu = theta_nu_init(gamma0, basis, basismatrix,
                                thetamu, thetab, thetac, ni, Pt, lambdac)
        thetac = theta_c_init(gamma0, basis, basismatrix,
                              thetamu, thetanu, thetab, thetac, ni, Pt, lambdac)
        thetab = theta_b_init(gamma0, basis, basismatrix,
                              thetamu, thetanu, thetab, thetac, ni, P, lambdab)

        criteria = max(
            np.linalg.norm(thetamu - mu_old) / max(np.linalg.norm(mu_old), 1e-10),
            np.linalg.norm(thetanu - nu_old) / max(np.linalg.norm(nu_old), 1e-10),
            np.linalg.norm(thetab - b_old) / max(np.linalg.norm(b_old), 1e-10),
            np.linalg.norm(thetac - c_old) / max(np.linalg.norm(c_old), 1e-10),
        )
        if criteria <= 1e-3:
            break

    return {'thetamu': thetamu, 'thetanu': thetanu,
            'thetab': thetab, 'thetac': thetac}
