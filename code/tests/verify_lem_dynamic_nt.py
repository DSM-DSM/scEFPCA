"""Verify the LEM Kalman fixed-dim_state fix (dynamic nt)

1. Dynamic nt (ni=[5,7,4]): used to crash (ValueError matmul mismatch)
   -> it should now run normally and return finite results
2. Fixed nt (ni=[5,5,5]): ntmax==nt, so it must match the per-time-point dimension behaviour from before the fix
   (equivalence holds by construction; finiteness and shapes are checked here)
3. kalmanfilter output shape: every b/Q entry should be (dim_state, dim_state), dim_state=ntmax+(p+1)J
"""

import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'estimation'))

from em_lem import kalmanfilter, statesmooth, Tcreate
from em_core import safe_solve

np.random.seed(42)


def build_inputs(ni, n_t, nb=4, nc=5, J=2, p=1):
    n = len(ni)
    total_n = int(np.sum(ni))
    # Observation coordinates (simplified: no dependence on a real grid)
    basis = np.random.randn(total_n, nb)
    basismatrix = np.random.randn(n_t, nc)
    # Parameters
    thetamu = np.random.randn(nb)
    thetanu = np.random.randn(nc)
    thetab = np.random.randn(nb)
    thetac = np.random.randn(nc)
    thetac = thetac / np.linalg.norm(thetac)
    Theta0 = np.random.randn(nb, J)
    Theta0 = Theta0 / np.sqrt(np.sum(Theta0 ** 2, axis=0))
    HJ0 = np.diag(np.abs(np.random.randn(J)) + 0.1)
    sigma20 = 1.0
    K0 = np.array([0.5, 0.5])[:p]
    T_base = Tcreate(K0, J, p)
    # pseudo-observations (the shape produced by the Laplace mode)
    x_update = np.random.randn(total_n)
    diagGamma = np.abs(np.random.randn(total_n)) + 0.1
    return (basis, basismatrix, thetamu, thetanu, thetab, thetac,
            Theta0, HJ0, T_base, K0, sigma20, x_update, diagGamma)


def kalmanfilter_ref(x_update, diagGamma, B, theta_mu, theta_nu,
                     theta_b, theta_c, c_t, HJ0, Theta0,
                     T_base, ni, sigma20):
    """Per-time-point dimension reference implementation (fixed nt; must be bit-identical to the new dim_state version)"""
    n_kal = len(ni)
    J = HJ0.shape[0]
    p = T_base.shape[0] // J - 1
    Theta_bc = np.outer(theta_b, theta_c)

    B1 = B[:int(ni[0])]
    c1 = c_t[0:1].T
    b1_gamma = (B1 @ Theta_bc @ c1).ravel()
    n1 = int(ni[0])
    dim1 = n1 + (p + 1) * J
    b1 = np.concatenate([b1_gamma, np.zeros((p + 1) * J)])
    Q1 = np.eye(dim1)
    Q1[:n1, :n1] = sigma20 * np.eye(n1)

    b_store, Q_store, invF_store, v_store = [], [], [], []
    bt, Qt = b1.copy(), Q1.copy()

    for t in range(n_kal):
        nt = int(ni[t])
        idx = slice(int(np.sum(ni[:t])), int(np.sum(ni[:t + 1])))
        gammat_vec = x_update[idx]
        diagGammat_vec = diagGamma[idx]
        Bt = B[idx]
        ct = c_t[t:t + 1].T

        b_store.append(bt.copy())
        Q_store.append(Qt.copy())

        S_tilde = np.hstack([np.eye(nt), np.zeros((nt, (p + 1) * J))])
        BtThbcCt = (Bt @ Theta_bc @ ct).ravel()
        mut_tilde = np.concatenate([BtThbcCt, np.zeros((p + 1) * J)])
        BtTheta0 = Bt @ Theta0
        BtTheta0_padded = np.hstack([np.zeros((nt, p * J)), BtTheta0])
        T_t_upper = BtTheta0_padded @ T_base
        T_t = np.vstack([
            np.hstack([np.zeros((nt, nt)), T_t_upper]),
            np.hstack([np.zeros(((p + 1) * J, nt)), T_base])
        ])
        barH_t = np.diag(np.concatenate([sigma20 * np.ones(nt), np.diag(HJ0), np.zeros(p * J)]))
        Gamma_t = np.diag(diagGammat_vec)

        ct_dot_tnu = (ct.T @ theta_nu).item()
        vt = gammat_vec - Bt @ theta_mu - ct_dot_tnu * np.ones(nt) - S_tilde @ bt
        Ft = Qt[:nt, :nt] + Gamma_t
        invFt = safe_solve(Ft, np.eye(nt))
        K_gain = Qt @ S_tilde.T @ invFt
        btt = bt + K_gain @ vt
        Qtt = Qt - K_gain @ S_tilde @ Qt

        invF_store.append(invFt)
        v_store.append(vt)
        if t < n_kal - 1:
            bt = T_t @ btt + mut_tilde
            Qt = T_t @ Qtt @ T_t.T + barH_t

    return {'b': b_store, 'Q': Q_store, 'invF': invF_store, 'v': v_store}


def statesmooth_ref(B, Theta0, invF, Q, b, v, ni, T_base):
    """Per-time-point dimension reference implementation (fixed nt)"""
    n = len(ni)
    J = Theta0.shape[1]
    p = T_base.shape[0] // J - 1
    ntmax = int(np.max(ni))
    total_n = int(np.sum(ni))

    gammahat = np.zeros(total_n)
    Gammahat = np.zeros((n * ntmax, ntmax))
    alphahat = np.zeros(J * n)
    Sigmahat = np.zeros((J * n, J))
    Vhat = np.zeros((J * n, (p + 1) * J))
    covGammaAlpha = np.zeros((J * n, ntmax))

    buf_dim = ntmax + (p + 1) * J
    rt_store = np.zeros(buf_dim)
    Nt_store = np.zeros((buf_dim, buf_dim))
    count = total_n

    for t in range(n - 1, -1, -1):
        nt = int(ni[t])
        dim = nt + (p + 1) * J
        bt, Qt, invFt, vt = b[t], Q[t], invF[t], v[t]
        S_tilde = np.hstack([np.eye(nt), np.zeros((nt, (p + 1) * J))])
        Bt = B[int(np.sum(ni[:t])):int(np.sum(ni[:t + 1]))]
        BtTheta0 = Bt @ Theta0
        BtTheta0_padded = np.hstack([np.zeros((nt, p * J)), BtTheta0])
        T_t_upper = BtTheta0_padded @ T_base
        T_t = np.vstack([
            np.hstack([np.zeros((nt, nt)), T_t_upper]),
            np.hstack([np.zeros(((p + 1) * J, nt)), T_base])
        ])
        rt = rt_store[:dim].copy()
        Nt = Nt_store[:dim, :dim].copy()
        Lt = T_t - T_t @ Qt @ S_tilde.T @ invFt @ S_tilde
        rt1 = S_tilde.T @ invFt @ vt + Lt.T @ rt
        Nt1 = S_tilde.T @ invFt @ S_tilde + Lt.T @ Nt @ Lt
        bthat = bt + Qt @ rt1
        Vt = Qt - Qt @ Nt1 @ Qt
        count -= nt
        gammahat[count:count + nt] = bthat[:nt]
        alphahat[t * J:(t + 1) * J] = bthat[nt + p * J:nt + (p + 1) * J]
        Gammahat[t * ntmax:t * ntmax + nt, :nt] = Vt[:nt, :nt]
        Sigmahat[t * J:(t + 1) * J, :] = Vt[nt + p * J:nt + (p + 1) * J,
                                              nt + p * J:nt + (p + 1) * J]
        Vhat[t * J:(t + 1) * J, :] = Vt[nt + p * J:nt + (p + 1) * J,
                                        nt:nt + (p + 1) * J]
        covGammaAlpha[t * J:(t + 1) * J, :nt] = Vt[nt + p * J:nt + (p + 1) * J, :nt]
        if t > 0:
            prev_nt = int(ni[t - 1])
            prev_dim = prev_nt + (p + 1) * J
            rt_store[:prev_dim] = rt1[:prev_dim]
            Nt_store[:prev_dim, :prev_dim] = Nt1[:prev_dim, :prev_dim]

    return {'gammahat': gammahat, 'Gammahat': Gammahat, 'alphahat': alphahat,
            'Sigmahat': Sigmahat, 'Vhat': Vhat, 'covGammaAlpha': covGammaAlpha}


def run_case(name, ni, n_t):
    (basis, basismatrix, thetamu, thetanu, thetab, thetac,
     Theta0, HJ0, T_base, K0, sigma20, x_update, diagGamma) = build_inputs(ni, n_t)
    J = Theta0.shape[1]
    p = K0.shape[0]
    ntmax = int(np.max(ni))
    dim_state = ntmax + (p + 1) * J
    print(f"\n=== {name}: ni={ni.tolist() if hasattr(ni,'tolist') else ni}, "
          f"ntmax={ntmax}, dim_state={dim_state} ===")
    try:
        res = kalmanfilter(x_update, diagGamma, basis,
                           thetamu, thetanu, thetab, thetac,
                           basismatrix, HJ0, Theta0, T_base, ni, sigma20)
    except Exception as e:
        print(f"  [FAIL] kalmanfilter raised: {type(e).__name__}: {e}")
        return False

    # Check the b/Q dimensions
    ok_b = all(b.shape == (dim_state,) for b in res['b'])
    ok_Q = all(Q.shape == (dim_state, dim_state) for Q in res['Q'])
    if not (ok_b and ok_Q):
        print(f"  [FAIL] b/Q dims: b[0]={res['b'][0].shape}, Q[0]={res['Q'][0].shape}, "
              f"expect ({dim_state},) / ({dim_state},{dim_state})")
        return False
    print(f"  [OK] kalmanfilter: {len(res['b'])} time points, all b/Q dims = {dim_state}")

    # v/invF dimensions
    for t, nt in enumerate(ni):
        if res['v'][t].shape != (nt,):
            print(f"  [FAIL] v[{t}] shape {res['v'][t].shape} != ({nt},)")
            return False
        if res['invF'][t].shape != (nt, nt):
            print(f"  [FAIL] invF[{t}] shape {res['invF'][t].shape} != ({nt},{nt})")
            return False

    try:
        smooth = statesmooth(basis, Theta0,
                             res['invF'], res['Q'], res['b'], res['v'],
                             ni, T_base)
    except Exception as e:
        print(f"  [FAIL] statesmooth raised: {type(e).__name__}: {e}")
        return False

    total_n = int(np.sum(ni))
    checks = {
        'gammahat': smooth['gammahat'].shape == (total_n,),
        'Gammahat': smooth['Gammahat'].shape == (len(ni) * ntmax, ntmax),
        'alphahat': smooth['alphahat'].shape == (J * len(ni),),
        'Sigmahat': smooth['Sigmahat'].shape == (J * len(ni), J),
        'Vhat': smooth['Vhat'].shape == (J * len(ni), (p + 1) * J),
        'covGammaAlpha': smooth['covGammaAlpha'].shape == (J * len(ni), ntmax),
    }
    for k, ok in checks.items():
        if not ok:
            print(f"  [FAIL] smooth[{k}] shape {smooth[k].shape}")
            return False
    finite = all(np.all(np.isfinite(smooth[k])) for k in checks)
    if not finite:
        print("  [FAIL] smooth result contains non-finite values")
        return False
    print(f"  [OK] statesmooth: all output shapes are correct and finite "
          f"(gammahat range [{smooth['gammahat'].min():.3f}, {smooth['gammahat'].max():.3f}])")
    return True


def compare_fixed_nt():
    """Fixed nt: new dim_state implementation vs the per-time-point reference -- must be bit-identical"""
    np.random.seed(7)
    ni = np.array([6, 6, 6])
    n_t = 3
    (basis, basismatrix, thetamu, thetanu, thetab, thetac,
     Theta0, HJ0, T_base, K0, sigma20, x_update, diagGamma) = build_inputs(ni, n_t)

    res = kalmanfilter(x_update, diagGamma, basis,
                       thetamu, thetanu, thetab, thetac,
                       basismatrix, HJ0, Theta0, T_base, ni, sigma20)
    ref = kalmanfilter_ref(x_update, diagGamma, basis,
                           thetamu, thetanu, thetab, thetac,
                           basismatrix, HJ0, Theta0, T_base, ni, sigma20)

    max_b = max(np.max(np.abs(a - c)) for a, c in zip(res['b'], ref['b']))
    max_Q = max(np.max(np.abs(a - c)) for a, c in zip(res['Q'], ref['Q']))
    max_v = max(np.max(np.abs(a - c)) for a, c in zip(res['v'], ref['v']))
    max_invF = max(np.max(np.abs(a - c)) for a, c in zip(res['invF'], ref['invF']))
    print(f"\n=== Fixed-nt bitwise equivalence check (filter) ===")
    print(f"  max|Δb|={max_b:.2e}, max|ΔQ|={max_Q:.2e}, "
          f"max|Δv|={max_v:.2e}, max|ΔinvF|={max_invF:.2e}")
    ok_f = max(max_b, max_Q, max_v, max_invF) < 1e-10

    smooth = statesmooth(basis, Theta0, res['invF'], res['Q'], res['b'], res['v'], ni, T_base)
    smooth_ref = statesmooth_ref(basis, Theta0, ref['invF'], ref['Q'], ref['b'], ref['v'], ni, T_base)
    deltas = {k: np.max(np.abs(smooth[k] - smooth_ref[k]))
              for k in ['gammahat', 'Gammahat', 'alphahat', 'Sigmahat', 'Vhat', 'covGammaAlpha']}
    print(f"=== Fixed-nt bitwise equivalence check (smooth) ===")
    for k, d in deltas.items():
        print(f"  max|Δ{k}|={d:.2e}")
    ok_s = max(deltas.values()) < 1e-10
    return ok_f and ok_s


if __name__ == "__main__":
    # Dynamic nt: the combination that used to crash
    ok1 = run_case("dynamic nt (used to crash)", np.array([5, 7, 4]), n_t=3)
    # Stronger dynamics: large swings
    ok2 = run_case("dynamic nt (large swings)", np.array([3, 10, 6, 2]), n_t=4)
    # Fixed nt: shapes and finiteness
    ok3 = run_case("fixed nt", np.array([6, 6, 6]), n_t=3)
    # Fixed-nt bitwise equivalence (vs the per-time-point reference implementation)
    ok4 = compare_fixed_nt()

    print("\n" + "=" * 60)
    print(f"dynamic nt (5,7,4):     {'PASS' if ok1 else 'FAIL'}")
    print(f"dynamic nt (3,10,6,2):   {'PASS' if ok2 else 'FAIL'}")
    print(f"fixed nt (6,6,6) shapes: {'PASS' if ok3 else 'FAIL'}")
    print(f"fixed nt bitwise equiv.: {'PASS' if ok4 else 'FAIL'}")
    print("=" * 60)
    sys.exit(0 if (ok1 and ok2 and ok3 and ok4) else 1)
