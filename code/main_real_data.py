#!/usr/bin/env python
"""
sEFPC Arctic sea ice real-data analysis (Python reproduction, VEM only)
=======================================================================
Two modes:
- analyze : T=310, full 2001-01..2026-10 fit
- forecast: 298 training months (2001-01..2025-10) + the 12 predicted months 2025-11..2026-10

Key implementation points:
- Stations: the 1-based first-month valid-cell mask is fixed across all
  months; the coordinates are those 1-based positions, np.where(mask)+1.
- Spatial basis: the same BPST pipeline as in the simulations, plus the sea ice
  script's own first-column normalisation (basis /= ||first column||).
- Temporal basis (deliberately different between the two modes):
analyze : Fourier(5, period=12) + a cubic B-spline without intercept (3 columns)
            + Fourier columns 2/3 * t/T (2 columns) -> nc=10
  forecast: Fourier(5) + monomials (t/T, t^2/T^2, t^3/T^3) -> nc=8
  Pt = the Fourier roughness penalty (5x5) zero-padded to nc.
- Initialization: EMinit(lambdab=lambdac=0) -> SVD initialization of Theta0
  (Zmat - mu1 - mu2 - mu1mu2).
- EM: VEM (max_iter=100, tol=0.005), sigma20=1.0, HJ0=diag(1,1),
  K0=(0.5,0.5), penalty = (1, 10, 10000) (the 5-fold leave-location-out CV winner on
  the v6 310-month cube; see settings/seaice_params.py).
- Forecast: AR(2) recursion for 12 steps of alpha, reconstructed
  gamma_forecast = mu + nu_f + b*c_f + Theta*alpha_f, prob = 1/(1+exp(-gamma)), month-by-month
  accuracy (the Table 3 convention).

Cross validation (optional, off by default):
- --cv turns on the leave-location-out K-fold CV ported from the R function
  CV_sEFPCMainEffect.R: the spatial cells are split into K contiguous blocks of one
  fixed permutation, each fold fits on the remaining cells with all T time points and
  scores the held-out cells, and the criterion is
  sum(fold misclassification counts) / (n_cells * T).
- The penalty grid is (GRID_MUS x GRID_MUT x GRID_PC) = 27 combinations, taken from
  settings/seaice_params.py (R lines 127-131 of MainEffects_seaice_data_analysis.R).
- Output: cv_results.csv (one row per fold), cv_summary.csv (one row per grid point,
  sorted by misclassification rate) and best_penalty.json, which --penalty-from reads
  back for a full fit. Without --cv the behaviour is unchanged.

Usage:
    python main_real_data.py --mode analyze
    python main_real_data.py --mode forecast
    python main_real_data.py --cv
    python main_real_data.py --cv --grid-subset 1,14 --folds 2 --max-iter 3 --out-dir DIR
    python main_real_data.py --mode analyze --penalty-from best_penalty.json
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paths import DATA_DIR, SEAICE_RESULT  # central path registry: data dir and sea ice results dir
from estimation.em_bridge import create_em_bridge
from models.basis_construction import (construct_spatial_basis,
                                       construct_temporal_basis, fourier_basis)
from models.cross_validation import LeaveLocationOutCV
from settings.seaice_params import GRID_MUS, GRID_MUT, GRID_PC, K_FOLD

# ---- fixed parameters (the v6 real-data setting; window 2001-01 .. 2026-10) ----
N_TOTAL = 310          # 2001-01 .. 2026-10
N_TRAIN = 298          # 2001-01 .. 2025-10 (310 - 12)
N_FORECAST = 12        # the 12 predicted months 2025-11 .. 2026-10
NBASIS_FOURIER = 5     # nbasis=5 (the default is 11)
PERIOD = 12.0
# J and the AR order stay module constants because init_chain and the forecasting block read
# them at call time.  The (J, p) CV grid overrides them through the environment (SEFPC_J /
# SEFPC_P), so run_cv_slice.py --J / --p can run any grid point without editing this file.
J = int(os.environ.get('SEFPC_J', 2))       # number of FPCs (default 2)
P_AR = int(os.environ.get('SEFPC_P', 2))    # AR order of the FPC scores (default 2)
D_ORDER, R_SMOOTH = 3, 1
PENALTY = (1.0, 10.0, 10000.0)   # 5-fold leave-location-out CV winner on the 310-month v6 cube (27-combination grid)
SIGMA20 = 1.0
DATA_FILE = DATA_DIR / 'seaice_list.npz'   # v6 cube, (304, 448, 310), domain 20,210 cells

# default output directory of the cross validation run: results_data/seaice/cv, the
# directory that holds the published (J, p) tables.  A fresh run writes its raw
# cv_results_slice.csv there as well; pass --out-dir to keep the raw slice elsewhere and
# leave the published tables untouched
CV_OUT_DEFAULT = Path(__file__).resolve().parents[1] / 'results_data' / 'seaice' / 'cv'


def peak_rss_mb():
    """Peak resident set size of this process in MB (Windows PeakWorkingSetSize, else ru_maxrss)"""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class _PMC(ctypes.Structure):
            _fields_ = [('cb', wt.DWORD), ('PageFaultCount', wt.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t),
                        ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t),
                        ('PeakPagefileUsage', ctypes.c_size_t)]

        k32 = ctypes.windll.kernel32
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        # K32GetProcessMemoryInfo needs explicit prototype, otherwise the handle is
        # passed as int and the call returns 0 on 64-bit Windows
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
        fn.restype = wt.BOOL
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / 1048576.0
    except Exception:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        pass
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1048576.0
    except Exception:
        return float('nan')


def load_data(data_file=None):
    """Load the data shipped with the package (DATA_DIR resolves to code/data via paths.py)

    data_file: optional alternative cube; it must ship the same 'data' key, shape
    (304, 448, N_TOTAL), 0/1 inside the domain and NaN outside.  The default is the
    v6 cube for the analysis window 2001-01 .. 2026-10 (310 months, 20,210 cells).
    """
    seaice = np.load(data_file if data_file else DATA_FILE)['data']
    V = np.load(DATA_DIR / 'V.npy')
    Tri = np.load(DATA_DIR / 'Tri.npy').astype(int)
    return seaice, V, Tri


def extract_fixed_stations(seaice, n_months):
    """Station grid: the 1-based positions of the first month's valid cells, fixed over all months"""
    mask = ~np.isnan(seaice[:, :, 0])
    rows, cols = np.where(mask)
    stations = np.column_stack([rows + 1.0, cols + 1.0])   # 1-based cell positions
    zmat = seaice[rows, cols, :n_months]                    # (n, T)
    z = zmat.T.reshape(-1)                                  # stacked by month (month-major)
    ni = np.full(n_months, len(rows), dtype=int)
    return stations, z, ni, (rows, cols)


def bs_cubic_no_intercept(t):
    """Cubic B-spline basis without intercept: boundary knots = range(t), no interior knot -> 3 columns"""
    knots = [t.min()] * 4 + [t.max()] * 4
    design = BSpline.design_matrix(t, knots, 3).toarray()   # (T, 4)
    return design[:, 1:]                                    # dropping the intercept column removes the first column


def build_temporal(mode, T):
    """Build the temporal basis and Pt (the two modes deliberately use different column layouts)"""
    t0 = np.arange(T, dtype=float)                          # Fourier row index 0..T-1
    F = fourier_basis(t0, NBASIS_FOURIER, PERIOD)           # (T, 5), fda column order
    Pt5 = construct_temporal_basis(np.arange(1, T + 1, dtype=float),
                                   nbasis_fourier=NBASIS_FOURIER,
                                   period=PERIOD)['Pt']     # (5, 5) Fourier roughness penalty
    t1 = np.arange(1, T + 1, dtype=float)                   # 1-based
    if mode == 'analyze':
        poly = bs_cubic_no_intercept(t1)                    # (T, 3)
        expand = F[:, 1:3] * (t1 / T)[:, None]              # (T, 2)
        B = np.hstack([F, poly, expand])                    # nc = 10
    else:
        poly = np.column_stack([t1 / T, (t1 / T) ** 2, (t1 / T) ** 3])
        B = np.hstack([F, poly])                            # nc = 8
    Pt = np.zeros((B.shape[1], B.shape[1]))
    Pt[:NBASIS_FOURIER, :NBASIS_FOURIER] = Pt5
    return B, Pt


def forecast_temporal_rows(T_train, n_fc):
    """Forecast rows of the temporal basis: Fourier(T_train+0..11) + monomials (T_train+1..12)/T_train"""
    t0 = np.arange(T_train, T_train + n_fc, dtype=float)
    F = fourier_basis(t0, NBASIS_FOURIER, PERIOD)
    tf = np.arange(T_train + 1, T_train + n_fc + 1, dtype=float) / T_train
    poly = np.column_stack([tf, tf ** 2, tf ** 3])
    return np.hstack([F, poly])                             # (n_fc, 8)


def init_chain(bridge, z, B1, basis, Bt, ni, P, Pt, nb, nc, T, n):
    """Initialisation chain: EMinit -> SVD Theta0 (Zmat uses the unstacked B1 for B'B)"""
    gamma0 = np.log(19.0) * (2.0 * z - 1.0)
    rng = np.random.RandomState(42)
    thetab0 = rng.uniform(-1, 1, nb)
    thetac0 = rng.uniform(-1, 1, nc)
    thetac0 = thetac0 / np.linalg.norm(thetac0)

    init = bridge.em_init(gamma0, basis, Bt, ni,
                          np.full(nb, 0.1), np.full(nc, 0.1),
                          thetab0, thetac0, P, Pt, 0.0, 0.0, max_iter=100)

    # Zdemean = Zmat - mu1_est(B*theta_mu) - mu2_est(Bt*theta_nu) - mu1mu2(outer(Bt*theta_c, B*theta_b))
    mu_spatial = B1 @ init['thetamu']                       # (n,)   spatial mean
    nu_temporal = Bt @ init['thetanu']                      # (T,)   temporal mean
    mu2t = Bt @ init['thetac']                              # (T,)   interaction-time
    mu1xy = B1 @ init['thetab']                             # (n,)   interaction-space
    Zmat = z.reshape(T, n)                                  # rows = month blocks
    Zd = (Zmat - mu_spatial[None, :] - nu_temporal[:, None]
          - np.outer(mu2t, mu1xy))
    _, _, Vt = np.linalg.svd(Zd, full_matrices=False)
    Phihat = Vt.T[:, :J]
    Theta01 = np.linalg.solve(B1.T @ B1, B1.T @ Phihat)
    Q, _ = np.linalg.qr(Theta01)
    return gamma0, init, Q[:, :J]


def run(mode, out_dir=None, init_file=None, save_init=None,
        max_iter=100, tol=0.005, theta_init='svd', theta_seed=0,
        data_file=None, penalty=None):
    """mode: analyze | forecast

    Optional arguments for controlled refits (defaults = the paper's original setting,
    the routine reproduction is unaffected):
      out_dir    output directory (default results/seaice/<mode>)
      init_file  read the initial values from an npz (gamma0/init items/Theta0), for
                 "same starting point, only the code changes"
      save_init  write this run's initial values to disk so other arms can reuse them
      max_iter/tol  convergence setting (default 100 / 5e-3, the VEM convention)
      theta_init random + theta_seed  multi-start stability experiment with a random
                 orthogonal Theta0
      data_file  alternative data cube (default data/seaice_list.npz)
      penalty    penalty triple [lambmus, lambmut, lambpc] (default PENALTY, the
                 CV winner on the v6 cube; use --penalty-from to feed another winner)
    """
    t_start = time.time()
    print("=" * 60)
    print(f"sEFPC Arctic Sea Ice Analysis (VEM only) - Mode: {mode}")
    print("=" * 60)

    seaice, V, Tri = load_data(data_file)
    print(f"Sea ice data: {seaice.shape}")

    penalty = tuple(PENALTY if penalty is None else penalty)
    print(f"Penalty (lambmus, lambmut, lambpc): {penalty}")

    T = N_TOTAL if mode == "analyze" else N_TRAIN
    stations, z, ni, (rows, cols) = extract_fixed_stations(seaice, T)
    n = ni[0]
    total_n = len(z)
    print(f"Time points: {T}, stations/month: {n}, total obs: {total_n}")

    print("Constructing spatial basis...")
    sp = construct_spatial_basis(V, Tri, d=D_ORDER, r=R_SMOOTH, stations=stations)
    B1 = sp['basis']
    # sea ice script's own normalization: divide by sqrt((B'B)[1,1]),
    # basis = rawbasis / that
    B1 = B1 / np.sqrt(B1[:, 0] @ B1[:, 0])
    basis = np.tile(B1, (T, 1))                             # stacked (total_n, nb)
    print(f"  Spatial basis: {B1.shape}")

    Bt, Pt = build_temporal(mode, T)
    print(f"  Temporal basis: {Bt.shape}")
    nb, nc = B1.shape[1], Bt.shape[1]

    bridge = create_em_bridge('bernoulli', 'VEM')
    gamma0, init, Theta0 = init_chain(bridge, z, B1, basis, Bt, ni,
                                      sp['P'], Pt, nb, nc, T, n)

    # ---- reading/writing the initial values (the "control variable" of a controlled refit) ----
    if init_file:
        with np.load(init_file) as zz:
            gamma0 = zz['gamma0'].copy()
            init = {k: zz[k].copy() for k in ('thetamu', 'thetanu', 'thetab', 'thetac')}
            Theta0 = zz['Theta0'].copy()
        print(f"Loaded init from {init_file}")
    else:
        print("Init chain: EMinit + SVD (deterministic, RandomState(42))")
    if theta_init == 'random':
        rng = np.random.RandomState(int(theta_seed))
        Q, _ = np.linalg.qr(rng.randn(Theta0.shape[0], Theta0.shape[1]))
        Theta0 = Q
        print(f"Random Theta0 (seed={theta_seed})")
    if save_init:
        np.savez(save_init, gamma0=gamma0,
                 thetamu=init['thetamu'], thetanu=init['thetanu'],
                 thetab=init['thetab'], thetac=init['thetac'], Theta0=Theta0)
        print(f"Saved init to {save_init}")

    print("Running VEM estimation...")
    t_em = time.time()
    em = bridge.em_algorithm(
        z, basis, Bt, sp['P'], Pt, ni,
        gamma0, np.diag([1.0] * J),
        init['thetamu'], init['thetanu'], init['thetab'], init['thetac'],
        Theta0, np.array([0.5] * P_AR), SIGMA20,
        penalty[0], penalty[1], penalty[2],
        max_iter=max_iter, tol=tol)                         # default 100/5e-3, the VEM convention
    print(f"  EM: {em['iter']} iters, converged={em.get('converged')}, "
          f"{time.time() - t_em:.1f}s, K={np.round(em['K'], 4)}, "
          f"HJ={np.round(np.diag(em['HJ']), 4)}")

    # ---- save ----
    out_dir = Path(out_dir) if out_dir else SEAICE_RESULT / mode
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, 'fit.npz'),
             thetamu=em['thetamu'], thetanu=em['thetanu'],
             thetab=em['thetab'], thetac=em['thetac'],
             Theta=em['Theta'], K=em['K'], HJ=em['HJ'],
             alphahat=em['alphahat'], gammahat=em['gammahat'],
             ni=ni, stations=stations, rows=rows, cols=cols,
             Phihat=B1 @ em['Theta'], iter=em['iter'])
    print(f"Saved fit to {out_dir}/fit.npz")

    # ---- diagnostic summary (for controlled refits: a few hundred KB instead of the 38 MB fit.npz) ----
    hj = np.diag(em['HJ']) if np.asarray(em['HJ']).ndim == 2 else np.asarray(em['HJ'])
    gvec = np.asarray(em['gammahat']).ravel()
    prob = 1.0 / (1.0 + np.exp(-gvec))
    pred = (prob >= 0.5).astype(int)
    ice = float((pred[z == 1] == 1).mean())
    water = float((pred[z == 0] == 0).mean())
    overall = float((pred == z).mean())
    wall = time.time() - t_start
    np.savez(os.path.join(out_dir, 'summary.npz'),
             Phihat=B1 @ em['Theta'], Theta=em['Theta'], K=em['K'], HJ=hj,
             iter=em['iter'], ice=ice, water=water, overall=overall,
             wall=wall, t_em=time.time() - t_em,
             thetamu=em['thetamu'], thetanu=em['thetanu'],
             thetab=em['thetab'], thetac=em['thetac'])
    print("SUMMARY mode=%s iter=%d K=%s HJ=%s ice=%.4f water=%.4f overall=%.4f "
          "t_em=%.0fs wall=%.0fs"
          % (mode, em['iter'], np.round(em['K'], 4).tolist(),
             np.round(hj, 1).tolist(), ice, water, overall,
             time.time() - t_em, wall))

    # ---- forecast (forecast mode only) ----
    if mode == "forecast":
        K = em['K']
        a = em['alphahat'].reshape(-1, J)                   # (T, J) rows = time
        alpha_fc = np.zeros((N_FORECAST, J))
        for t in range(N_FORECAST):
            alpha_fc[t] = K[0] * (a[-1] if t == 0 else alpha_fc[t - 1]) \
                        + K[1] * (a[-2] if t <= 1 else alpha_fc[t - 2])

        Bf = forecast_temporal_rows(N_TRAIN, N_FORECAST)    # (12, 8)
        nu_f = Bf @ em['thetanu']                           # (12,)
        c_f = Bf @ em['thetac']                             # (12,)
        mu_f = (np.tile((B1 @ em['thetamu'])[:, None], (1, N_FORECAST))
                + np.tile(nu_f[None, :], (n, 1))
                + np.outer(B1 @ em['thetab'], c_f))
        gamma_fc = mu_f.copy()
        for j in range(J):
            gamma_fc += np.outer(B1 @ em['Theta'][:, j], alpha_fc[:, j])
        prob = 1.0 / (1.0 + np.exp(-gamma_fc))
        pred = prob >= 0.5

        z_test = seaice[rows, cols, N_TRAIN:N_TOTAL]        # (n, 12)
        acc = (pred == z_test).mean(axis=0)
        ice_recall = (pred[z_test == 1] == 1).mean()
        water_recall = (pred[z_test == 0] == 0).mean()
        overall = (pred == z_test).mean()

        # the 12 predicted months are 2025-11 .. 2026-10 (N_TRAIN .. N_TOTAL-1)
        fc_months = [f"2025-{m:02d}" for m in (11, 12)] + \
                    [f"2026-{m:02d}" for m in range(1, 11)]
        with open(os.path.join(out_dir, 'forecast_results.csv'), 'w') as f:
            f.write("month,accuracy\n")
            for m, a_ in zip(fc_months, acc):
                f.write(f"{m},{a_:.5f}\n")
        print(f"Per-month accuracy 2025-11..2026-10: {np.round(acc, 5).tolist()}")
        print(f"Overall: {overall:.4f}  ice recall: {ice_recall:.4f}  "
              f"water recall: {water_recall:.4f}")
        np.savez(os.path.join(out_dir, 'forecast.npz'),
                 alpha_fc=alpha_fc, gamma_fc=gamma_fc, prob=prob,
                 acc=acc, ice_recall=ice_recall, water_recall=water_recall)

    print(f"Total wall time: {time.time() - t_start:.1f}s")
    print("=" * 60)
    print("Analysis complete!")
    print("=" * 60)


def parse_grid_subset(text, n_total):
    """1-based grid ids '1,14,27' -> 0-based list [0, 13, 26]; None/'' -> all grid points"""
    if not text:
        return None
    ids = []
    for tok in str(text).replace(' ', '').split(','):
        if not tok:
            continue
        k = int(tok)
        if not 1 <= k <= n_total:
            raise SystemExit(f"--grid-subset id {k} outside 1..{n_total}")
        ids.append(k - 1)
    return ids


def run_cv(data_file=None, out_dir=None, grid_subset=None, folds=None, max_iter=100,
           tol=0.005, seed=1):
    """Leave-location-out K-fold CV over the penalty grid (port of CV_sEFPCMainEffect.R)

    One row per fold in cv_results.csv, one sorted row per grid point in cv_summary.csv,
    and the winner in best_penalty.json. The criterion of a grid point is
    sum(fold misclassification counts) / (n_cells * T) (R line 126), n_cells = the number
    of domain cells of the loaded cube and T = 310 months.
    """
    t_start = time.time()
    out_dir = Path(out_dir) if out_dir else CV_OUT_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    folds = int(folds) if folds else int(K_FOLD)

    print("=" * 60)
    print("sEFPC Arctic Sea Ice - leave-location-out cross validation")
    print("=" * 60)

    seaice, V, Tri = load_data(data_file)
    T = N_TOTAL
    stations, z, ni, (rows, cols) = extract_fixed_stations(seaice, T)
    n = int(ni[0])
    print(f"Data: {seaice.shape}  T={T}  domain cells={n}  total obs={len(z)}")

    sp = construct_spatial_basis(V, Tri, d=D_ORDER, r=R_SMOOTH, stations=stations)
    B1 = sp['basis']
    B1 = B1 / np.sqrt(B1[:, 0] @ B1[:, 0])                  # the sea ice script's normalisation
    Bt, Pt = build_temporal('analyze', T)                   # same temporal layout as the analyze mode
    print(f"  Spatial basis: {B1.shape}   Temporal basis: {Bt.shape}")

    bridge = create_em_bridge('bernoulli', 'VEM')

    def init_fn(z_tr, B1_tr, basis_tr, Bt_tr, ni_tr, P_tr, Pt_tr):
        """The project's existing initialisation chain, restricted to the fold's cells"""
        nb_, nc_ = B1_tr.shape[1], Bt_tr.shape[1]
        return init_chain(bridge, z_tr, B1_tr, basis_tr, Bt_tr, ni_tr, P_tr, Pt_tr,
                          nb_, nc_, len(ni_tr), int(ni_tr[0]))

    cv = LeaveLocationOutCV(K_fold=folds, seed=seed)
    fold_list = cv.fold_indices(n)
    grid = cv.grid_points(GRID_MUS, GRID_MUT, GRID_PC)
    subset = parse_grid_subset(grid_subset, len(grid))
    active = grid if subset is None else [grid[i] for i in subset]
    print(f"  Grid: {len(grid)} combinations, running {len(active)}; "
          f"K_fold={folds}, max_iter={max_iter}, tol={tol}, seed={seed}")
    print(f"  Fold sizes: {[len(tr) + len(te) for _, tr, te in fold_list][:1]} cells, "
          f"held out per fold {[len(te) for _, _, te in fold_list]}")

    results = []
    for gi, pen in enumerate(active):
        print(f"[cv] combo {gi + 1}/{len(active)} lambdas=({pen[0]:g}, {pen[1]:g}, {pen[2]:g})")
        fold_rows = cv.run_penalty(z, B1, Bt, sp['P'], Pt, pen, init_fn,
                                   bridge.em_algorithm, max_iter=max_iter, tol=tol,
                                   folds=fold_list)
        for r in fold_rows:
            r['lambmus'], r['lambmut'], r['lambpc'] = pen
            r['misclass_rate'] = r['n_misclass'] / float(n * T)
            print("[cv]   fold %d/%d n_test=%d n_misclass=%d rate=%.6f iter=%d "
                  "diverged=%s wall=%.1fs cpu=%.1fs peak_rss_mb=%.0f"
                  % (r['k_fold'], folds, r['n_test'], r['n_misclass'],
                     r['misclass_rate'], r['iter'], r['diverged'], r['wall'],
                     r['cpu'], peak_rss_mb()))
        results.extend(fold_rows)

    res_path = os.path.join(out_dir, 'cv_results.csv')
    with open(res_path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['lambmus', 'lambmut', 'lambpc', 'k_fold', 'n_test', 'n_misclass',
                    'misclass_rate', 'n_cell_months', 'iter', 'diverged', 'wall_s',
                    'cpu_s'])
        for r in results:
            w.writerow([f"{r['lambmus']:g}", f"{r['lambmut']:g}", f"{r['lambpc']:g}",
                        r['k_fold'], r['n_test'], r['n_misclass'],
                        f"{r['misclass_rate']:.8f}", r['n_cell_months'], r['iter'],
                        int(bool(r['diverged'])), f"{r['wall']:.1f}",
                        f"{r['cpu']:.1f}"])
    print(f"  -> {res_path} ({len(results)} rows)")

    summary = []
    for pen in active:
        rows_p = [r for r in results
                  if (r['lambmus'], r['lambmut'], r['lambpc']) == pen]
        n_mis = sum(r['n_misclass'] for r in rows_p)
        n_cm = sum(r['n_cell_months'] for r in rows_p)
        summary.append({'lambmus': pen[0], 'lambmut': pen[1], 'lambpc': pen[2],
                        'k_fold': len(rows_p), 'n_misclass_total': n_mis,
                        'n_cell_months': n_cm,
                        'misclass_rate': (n_mis / n_cm) if n_cm else float('nan')})
    summary.sort(key=lambda s: s['misclass_rate'])
    sum_path = os.path.join(out_dir, 'cv_summary.csv')
    with open(sum_path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['rank', 'lambmus', 'lambmut', 'lambpc', 'k_fold',
                    'n_misclass_total', 'n_cell_months', 'misclass_rate'])
        for i, s in enumerate(summary, 1):
            w.writerow([i, f"{s['lambmus']:g}", f"{s['lambmut']:g}", f"{s['lambpc']:g}",
                        s['k_fold'], s['n_misclass_total'], s['n_cell_months'],
                        f"{s['misclass_rate']:.8f}"])
    print(f"  -> {sum_path}")

    best = summary[0]
    best_path = os.path.join(out_dir, 'best_penalty.json')
    with open(best_path, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump({'lambmus': best['lambmus'], 'lambmut': best['lambmut'],
                   'lambpc': best['lambpc'],
                   'penalty': [best['lambmus'], best['lambmut'], best['lambpc']],
                   'misclass_rate': best['misclass_rate'],
                   'n_misclass_total': best['n_misclass_total'],
                   'k_fold': best['k_fold'],
                   'n_cells': n, 'T': T, 'seed': int(seed),
                   'max_iter': int(max_iter), 'tol': tol,
                   'grid_size': len(grid), 'grid_evaluated': len(active),
                   'criterion': 'sum(fold misclass counts)/(n_cells*T), R CV_sEFPCMainEffect.R line 126',
                   'rng_note': 'numpy seed is reproducible but not bit-identical to R sample()'},
                  fh, indent=2)
        fh.write('\n')
    print(f"  -> {best_path}")
    print(f"  best lambdas = ({best['lambmus']:g}, {best['lambmut']:g}, {best['lambpc']:g})  "
          f"misclass_rate = {best['misclass_rate']:.6f}  "
          f"({best['n_misclass_total']} / {best['n_cell_months']} cell-months)")
    print(f"  CV wall time: {time.time() - t_start:.1f}s")
    return results, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="sEFPC Arctic Sea Ice Analysis (VEM)")
    parser.add_argument("--mode", type=str, default="analyze",
                        choices=["analyze", "forecast"])
    parser.add_argument("--out-dir", type=str, default=None,
                        help="output directory (default paths.SEAICE_RESULT/<mode>, "
                             "or results_data/seaice/cv with --cv)")
    parser.add_argument("--init-file", type=str, default=None,
                        help="read the initial values from an npz (fixed-start A/B comparison)")
    parser.add_argument("--save-init", type=str, default=None,
                        help="write this run's initial values to disk")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=0.005)
    parser.add_argument("--theta-init", type=str, default="svd",
                        choices=["svd", "random"])
    parser.add_argument("--theta-seed", type=int, default=0)
    parser.add_argument("--data-file", type=str, default=None,
                        help="alternative data cube (default code/data/seaice_list.npz, the v6 "
                             "310-month cube; pass a path to use another cube)")
    parser.add_argument("--penalty-from", type=str, default=None,
                        help="read the penalty triple from a best_penalty.json written by --cv")
    parser.add_argument("--cv", action="store_true",
                        help="run the leave-location-out K-fold cross validation instead of a fit")
    parser.add_argument("--grid-subset", type=str, default=None,
                        help="1-based grid ids to run, e.g. 1,14,27 (default: all)")
    parser.add_argument("--folds", type=int, default=None,
                        help="number of CV folds (default settings.seaice_params.K_FOLD = 5)")
    parser.add_argument("--seed", type=int, default=1,
                        help="seed of the cell permutation used by the CV folds")
    a = parser.parse_args()

    penalty = None
    if a.penalty_from:
        with open(a.penalty_from, encoding='utf-8') as fh:
            payload = json.load(fh)
        penalty = (float(payload['lambmus']), float(payload['lambmut']),
                   float(payload['lambpc']))

    if a.cv:
        run_cv(data_file=a.data_file, out_dir=a.out_dir, grid_subset=a.grid_subset,
               folds=a.folds, max_iter=a.max_iter, tol=a.tol, seed=a.seed)
    else:
        run(a.mode, out_dir=a.out_dir, init_file=a.init_file, save_init=a.save_init,
            max_iter=a.max_iter, tol=a.tol, theta_init=a.theta_init,
            theta_seed=a.theta_seed, data_file=a.data_file, penalty=penalty)
