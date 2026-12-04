"""
EM algorithm bridge module (pure Python)
========================================
Self-contained Python implementation of the sEFPC EM algorithm, organized function by function along the paper algorithm.

The four settings are unified into one framework:
- Bernoulli-VEM, Bernoulli-LEM, Poisson-VEM, Poisson-LEM

Paper reference: Shen et al. (JASA)
"""

import os

import numpy as np

# Support both package import (`..em_core`) and direct run (`em_core`)
try:
    from .em_core import (b_prime, b_prime_prime, optim_sphere, obj_func,
                           theta_mu_update, theta_nu_update, theta_b_update, theta_c_update,
                           sigma2_update_vem, sigma2_update_lem,
                           Theta_update_vem, Theta_update_lem,
                           sub_matrix, sub_vector, safe_solve)
    from .em_init import EMinit
    from .em_vem import update_gamma_vem, update_alpha_vem, EMalgorithm_VEM
    from .em_lem import Update_Mode, Tcreate, kalmanfilter, statesmooth, EMalgorithm_LEM
except ImportError:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from em_core import (b_prime, b_prime_prime, optim_sphere, obj_func,
                          theta_mu_update, theta_nu_update, theta_b_update, theta_c_update,
                          sigma2_update_vem, sigma2_update_lem,
                          Theta_update_vem, Theta_update_lem,
                          sub_matrix, sub_vector, safe_solve)
    from em_init import EMinit
    from em_vem import update_gamma_vem, update_alpha_vem, EMalgorithm_VEM
    from em_lem import Update_Mode, Tcreate, kalmanfilter, statesmooth, EMalgorithm_LEM


class EMBridgeBase:
    """Unified interface of the EM algorithm

    Parameters:
        family: "bernoulli" | "poisson"
        method: "VEM" | "LEM"
    """

    def __init__(self, family: str = "bernoulli", method: str = "VEM"):
        self.family = family
        self.method = method

    # ---- User interface: em_init + em_algorithm ----

    def em_init(self, gamma0, basis, basismatrix, ni,
                thetamu0, thetanu0, thetab0, thetac0,
                P, Pt, lambdab, lambdac, max_iter=100):
        """EM initialisation -> calls em_init.EMinit"""
        return EMinit(gamma0, basis, basismatrix, ni,
                      thetamu0, thetanu0, thetab0, thetac0,
                      P, Pt, lambdab, lambdac, max_iter)

    def em_algorithm(self, z, basis, basismatrix, P, Pt, ni, gamma0,
                     HJ0, thetamu0, thetanu0, thetab0, thetac0,
                     Theta0, K0, sigma20, lambmus, lambmut, lambpc,
                     max_iter=50, tol=1e-4):
        """Main EM algorithm -> dispatches to VEM or LEM"""
        if self.method == "VEM":
            return EMalgorithm_VEM(z, basis, basismatrix, P, Pt, ni,
                                   gamma0, HJ0,
                                   thetamu0, thetanu0, thetab0, thetac0,
                                   Theta0, K0, sigma20,
                                   lambmus, lambmut, lambpc,
                                   self.family, max_iter, tol)
        else:
            # The LEM convergence semantics are hard-coded:
            #   Maxiter = 50, EM convergence tolerance = 0.05 (criterion = relative change of gamma).
            # Unlike VEM (100/0.005), the max_iter/tol passed in by the caller have no effect.
            # SEFPC_LEM_MAXITER can override the iteration cap (monitoring / certified re-runs only; the default 50 keeps the original semantics).
            _mi = int(os.environ.get('SEFPC_LEM_MAXITER', '50'))
            return EMalgorithm_LEM(z, basis, basismatrix, P, Pt, ni,
                                   gamma0, HJ0,
                                   thetamu0, thetanu0, thetab0, thetac0,
                                   Theta0, K0, sigma20,
                                   lambmus, lambmut, lambpc,
                                   self.family, _mi, 0.05)

    # ---- sigma2_update: pick the version according to method ----
    def sigma2_update(self, *args, **kwargs):
        """M-step sigma^2 update (VEM/LEM selected automatically)"""
        if self.method == "VEM":
            return sigma2_update_vem(*args, **kwargs)
        else:
            return sigma2_update_lem(*args, **kwargs)

    # ---- Theta_update: pick the version according to method ----
    def Theta_update(self, *args, **kwargs):
        """M-step Theta update (VEM/LEM selected automatically)"""
        if self.method == "VEM":
            return Theta_update_vem(*args, **kwargs)
        else:
            return Theta_update_lem(*args, **kwargs)

    # ---- Low-level functions (for debugging / custom use) ----

    def update_gamma_vem(self, *args):
        return update_gamma_vem(*args, self.family)

    def update_alpha_vem(self, *args):
        return update_alpha_vem(*args)

    def Update_Mode(self, *args):
        return Update_Mode(*args, self.family)

    def optim_sphere(self, *args, **kwargs):
        return optim_sphere(*args, **kwargs)

    # Static methods: theta_mu, theta_nu, theta_b, theta_c do not depend on method
    theta_mu_update = staticmethod(theta_mu_update)
    theta_nu_update = staticmethod(theta_nu_update)
    theta_b_update = staticmethod(theta_b_update)
    theta_c_update = staticmethod(theta_c_update)


def create_em_bridge(family: str = "bernoulli", method: str = "VEM") -> EMBridgeBase:
    """Factory function: create an EM bridge instance"""
    return EMBridgeBase(family=family, method=method)


# ==============================================================================
# Module tests
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("em_bridge.py (Pure Python) Unit Tests")
    print("=" * 60)

    x_test = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    print("\n1. Link functions:")
    bp = b_prime(x_test, "bernoulli")
    bpp = b_prime_prime(x_test, "bernoulli")
    assert np.allclose(bp, 1.0 / (1.0 + np.exp(-x_test)))
    print("   [OK]")

    print("\n2. EM Bridge creation:")
    b1 = create_em_bridge("bernoulli", "VEM")
    b2 = create_em_bridge("poisson", "LEM")
    assert b1.family == "bernoulli" and b1.method == "VEM"
    assert b2.family == "poisson" and b2.method == "LEM"
    print("   [OK]")

    print("\n3. Stiefel optimization:")
    np.random.seed(42)
    nb = 5
    A = np.eye(nb) + 0.5 * np.ones((nb, nb))
    m = np.random.randn(nb)
    th0 = np.random.randn(nb); th0 = th0 / np.linalg.norm(th0)
    th = optim_sphere(th0, m, A)
    assert abs(np.linalg.norm(th) - 1.0) < 1e-10
    print(f"   [OK] theta norm = {np.linalg.norm(th):.6f}")

    print("\n4. EM init:")
    np.random.seed(42)
    no, nb_t, nc_t, nt = 20, 5, 3, 5
    g = np.random.randn(no)
    B = np.random.randn(no, nb_t)
    cm = np.random.randn(nt, nc_t)
    ni = np.full(nt, no // nt, dtype=int)
    ni[-1] += no - np.sum(ni)
    r = EMinit(g, B, cm, ni, np.zeros(nb_t), np.zeros(nc_t), np.ones(nb_t), np.ones(nc_t),
               np.eye(nb_t), np.eye(nc_t), 0.0, 0.0, max_iter=3)
    assert r['thetamu'].shape == (nb_t,)
    assert r['thetanu'].shape == (nc_t,)
    print("   [OK]")

    print("\n5. Full VEM mini-pipeline:")
    b = create_em_bridge("bernoulli", "VEM")
    r2 = b.em_init(g, B, cm, ni, np.zeros(nb_t), np.zeros(nc_t), np.ones(nb_t), np.ones(nc_t),
                   np.eye(nb_t), np.eye(nc_t), 0.0, 0.0, max_iter=2)
    Theta0_t = np.random.randn(nb_t, 2)
    HJ0 = np.diag([1.0, 0.1])
    K0 = np.array([0.5, 0.5])
    result = b.em_algorithm(
        g, B, cm, np.eye(nb_t), np.eye(nc_t), ni, g, HJ0,
        r2['thetamu'], r2['thetanu'], r2['thetab'], r2['thetac'],
        Theta0_t, K0, 1.0, 1.0, 0.1, 1.0, max_iter=3)
    assert 'sigma' in result
    print(f"   sigma={result['sigma']:.4f}, iter={result['iter']}")
    print("   [OK]")

    print("\n6. LEM mini-pipeline:")
    b_lem = create_em_bridge("bernoulli", "LEM")
    r_lem = b_lem.em_algorithm(
        g, B, cm, np.eye(nb_t), np.eye(nc_t), ni, g, HJ0,
        r2['thetamu'], r2['thetanu'], r2['thetab'], r2['thetac'],
        Theta0_t, K0, 1.0, 1.0, 0.1, 1.0, max_iter=2)
    assert 'sigma' in r_lem
    print(f"   sigma={r_lem['sigma']:.4f}, iter={r_lem['iter']}")
    print("   [OK]")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
