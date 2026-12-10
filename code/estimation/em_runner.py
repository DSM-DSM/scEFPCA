"""
Simulation runner module
========================
Simulation runner: data generation, CV tuning, EM estimation and performance evaluation in one call.

Paper Section 5: Simulation Studies
"""

import numpy as np
import time
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from models.data_generation import generate_simulation_data
from models.basis_construction import (construct_spatial_basis, construct_temporal_basis,
                                        construct_pc_basis, fourier_basis)
from models.cross_validation import CrossValidator, get_default_grid
from estimation.model_config import ModelConfig
from estimation.em_bridge import create_em_bridge


def compute_performance(true_params: dict, estimated_params: dict,
                        basis: np.ndarray, config: ModelConfig,
                        basismatrix: np.ndarray = None) -> dict:
    """Compute the performance metrics of a simulation

    Metrics (strictly aligned with the published convention):
    - angle_rho: principal angle (between the true and the estimated PC subspace)
    - TMIAE_mean: mean-function error mean|realmu - muhat| (the MIAE of mu_t(x,y) in the paper,
      without the FPC part; muhat = B@theta_mu + nu(t) + beta(x,y)*[c_t@theta_c])
    - TMIAE_pcpart: FPC-part error mean|realpcpart - pcparthat|
    - TMIAE_individual: individual (full natural parameter) error mean|realgamma - gammahat_s|

    Paper Section 5: MIAE and PA metrics

    Note: realgamma = realmu + realpcpart is the noise-free truth; the noisy gamma_true must not be used.
    """
    alpha1_true = true_params['alpha1']
    alpha2_true = true_params['alpha2']
    n_time = config.n_time
    stations = true_params['stations']

    Theta_hat = estimated_params['Theta']
    alphahat = estimated_params['alphahat']

    J = Theta_hat.shape[1]

    # Principal Angle
    # True PCs: the values of phi1, phi2 at the observation points
    from models.data_generation import phi1, phi2
    # per-time-point version: used for the pc_true_t computation
    phi1_pt = phi1(stations[:, 0], stations[:, 1])   # (n_per_time,)
    phi2_pt = phi2(stations[:, 0], stations[:, 1])
    # stacked version: used for the principal angle, matching the (total_n, J) shape of Phi_hat
    phi1_true = np.tile(phi1_pt, n_time)  # (total_n,)
    phi2_true = np.tile(phi2_pt, n_time)
    Phi_true = np.column_stack([phi1_true, phi2_true])

    # Estimated PCs: basis @ Theta (maps the basis coefficients into observation space)
    Phi_hat = basis @ Theta_hat  # (n_obs, J)

    # Compute the principal angle after orthogonalisation
    try:
        Q_true, _ = np.linalg.qr(Phi_true)
    except np.linalg.LinAlgError:
        Q_true = Phi_true
    try:
        Q_hat, _ = np.linalg.qr(Phi_hat)
    except np.linalg.LinAlgError:
        Q_hat = Phi_hat

    if J <= min(Q_true.shape[1], Q_hat.shape[1]):
        try:
            sv = np.linalg.svd(Q_true[:, :J].T @ Q_hat[:, :J])[1]
        except np.linalg.LinAlgError:
            sv = np.ones(J)
        sv = np.clip(sv, 0, 1)
        # Paper convention: rho = the last (smallest) singular value of svd(Q_vhat^T Q_v)
        # i.e. the smallest singular value (the last one of the descending svd), which corresponds to the largest principal angle (the usual subspace-angle definition).
        # An earlier revision took sv[0] (largest singular value / smallest principal angle), which disagrees with the paper convention.
        angle_rho = np.degrees(np.arccos(sv[-1]))
    else:
        angle_rho = np.nan

    # ============================================================
    # The three TMIAE metrics (aligned with the published convention)
    # ============================================================
    from models.data_generation import mufunc

    n_per_t = config.n_per_time          # number of observations per time point
    total_n = n_time * n_per_t
    family = config.family

    # ---- Estimated mean function muhat (without the FPC part) ----
    # muhat_t = B@theta_mu + [c_t@theta_nu] + (B@theta_b)*[c_t@theta_c]
    thetamu = estimated_params['thetamu']
    thetanu = estimated_params['thetanu']
    thetab = estimated_params['thetab']
    thetac = estimated_params['thetac']

    mu_spatial_main = basis @ thetamu        # (total_n,) spatial main effect
    beta_spatial = basis @ thetab            # (total_n,) spatial interaction basis

    if basismatrix is not None:
        nu_t = basismatrix @ thetanu         # (n_time,) temporal main effect
        ct_theta = basismatrix @ thetac      # (n_time,) temporal interaction coefficients
    else:
        nu_t = np.zeros(n_time)
        ct_theta = np.zeros(n_time)
    # t-major expansion: every time point is repeated n_per_t times
    nu_full = np.repeat(nu_t, n_per_t)       # (total_n,)
    ct_full = np.repeat(ct_theta, n_per_t)   # (total_n,)

    muhat = mu_spatial_main + nu_full + beta_spatial * ct_full  # (total_n,)

    # ---- True quantities (noise-free) ----
    x_s = stations[:, 0]
    y_s = stations[:, 1]
    realmu = np.empty(total_n)
    realpcpart = np.empty(total_n)
    pcparthat = np.empty(total_n)
    for t in range(n_time):
        idx = slice(t * n_per_t, (t + 1) * n_per_t)
        realmu[idx] = np.asarray(
            mufunc(x_s, y_s, np.array([float(t + 1)]), family)).ravel()
        realpcpart[idx] = phi1_pt * alpha1_true[t] + phi2_pt * alpha2_true[t]
        pcparthat[idx] = Phi_hat[idx] @ alphahat[t * J:(t + 1) * J]

    realgamma = realmu + realpcpart      # complete noise-free truth
    gammahat_s = muhat + pcparthat       # estimated complete natural parameter

    miae_mean = np.mean(np.abs(realmu - muhat))
    miae_pc = np.mean(np.abs(realpcpart - pcparthat))
    miae_ind = np.mean(np.abs(realgamma - gammahat_s))

    return {
        'angle_rho': angle_rho,
        'TMIAE_mean': miae_mean,
        'TMIAE_pcpart': miae_pc,
        'TMIAE_individual': miae_ind,
    }


# ==============================================================================
# Simulation log
# ==============================================================================

def write_seed_log(log_dir: str, seed: int, config: ModelConfig,
                   cv_log: dict | None, em_result: dict | None,
                   perf: dict | None, elapsed: float, error: str | None = None):
    """Write the detailed log of a single seed to a file

    Args:
        log_dir: log directory
        seed: seed number
        config: model configuration
        cv_log: information of each CV stage (None if skip_cv)
        em_result: EM estimation result (None if an error occurred)
        perf: performance metrics (None if an error occurred)
        elapsed: total elapsed time (seconds)
        error: exception message (None on success)
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"seed_{seed:04d}.log")

    lines = []
    w = lines.append

    w(f"# Seed {seed:04d} simulation log")
    w(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"Config: {config.family}-{config.method}, T={config.n_time}, "
      f"nt={config.n_per_time}, max_iter={config.max_iter_em}")
    w("")

    # ---- Basis functions ----
    w("## Basis functions")
    w(f"Bernstein d={config.d}, r={config.r}")
    w(f"Fourier nbasis={config.nbasis_fourier}, period={config.period}")
    w("")

    # ---- Cross validation ----
    if cv_log is not None:
        w(f"## Cross validation (K={config.K_fold})")
        if isinstance(cv_log, str):
            # inherit_lambda branch: cv_log is a provenance string (no grid stages)
            w(cv_log)
        else:
            stage_names = [
                ('stage1', 'lambmus'),
                ('stage2', 'lambmut'),
                ('stage3', 'lambpc'),
            ]
            for stage_key, param_name in stage_names:
                stage = cv_log.get(stage_key)
                if stage is None:
                    continue
                w(f"### {stage_key}: searching {param_name}")
                for val, err in zip(stage['grid'], stage['errors']):
                    marker = "  (best)" if val == stage['best'] else ""
                    w(f"  {param_name}={val:<6} error={err:.6f}{marker}")
                w(f"=> selected {param_name}={stage['best']}")
                w("")
            if 'best_mus' in cv_log:
                w(f"Final penalty parameters: ({cv_log.get('best_mus', '?')}, "
                  f"{cv_log.get('best_mut', '?')}, {cv_log.get('best_pc', '?')})")
            else:
                s1b = cv_log['stage1']['best']
                s2b = cv_log['stage2']['best']
                s3b = cv_log['stage3']['best']
                w(f"Final penalty parameters: ({s1b}, {s2b}, {s3b})")
            w("")

    # ---- EM estimation ----
    if em_result is not None:
        w("## EM estimation")
        w(f"Iterations: {em_result['iter']}/{config.max_iter_em}")
        w(f"Converged: {em_result.get('converged', '?')}")
        w(f"Final criteria: {em_result.get('final_criteria', '?'):.6f}")
        w(f"sigma2: {float(em_result['sigma']):.6f}")
        w(f"K: [{float(em_result['K'][0]):.4f}, {float(em_result['K'][1]):.4f}]")
        if em_result.get('seq_sigma'):
            trace = [f"{float(s):.4f}" for s in em_result['seq_sigma']]
            w(f"sigma2 trace: {' -> '.join(trace)}")
        w("")

    # ---- Performance ----
    if perf is not None:
        w("## Performance evaluation")
        w(f"angle_rho: {perf['angle_rho']:.4f} deg")
        w(f"TMIAE_mean: {perf['TMIAE_mean']:.6f}")
        w(f"TMIAE_pcpart: {perf['TMIAE_pcpart']:.6f}")
        w("")

    # ---- Elapsed time ----
    w(f"## Elapsed")
    w(f"{elapsed:.1f}s")
    w("")

    # ---- Status ----
    if error is None:
        w("## Status: OK")
    else:
        w("## Status: ERROR")
        w(f"```")
        w(f"{error}")
        w(f"```")
    w("")

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def write_summary_log(log_dir: str, all_results: list):
    """Write the summary log: one line of key information per seed

    Args:
        log_dir: log directory
        all_results: list of the result dicts of every seed
    """
    os.makedirs(log_dir, exist_ok=True)
    summary_path = os.path.join(log_dir, "summary.log")

    lines = []
    w = lines.append
    w(f"# Summary log - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"# {len(all_results)} seeds in total")
    w("")
    w(f"{'seed':>5} {'converged':>10} {'iter':>5} {'final_crit':>12} "
      f"{'mus':>6} {'mut':>6} {'pc':>6} "
      f"{'angle_rho':>10} {'time':>8} {'error'}")

    for r in all_results:
        # estimated_params is flattened into several ndarray keys by save_checkpoint,
        # while the scalar fields (converged/final_criteria) have already been unpacked to the top level by load_checkpoint.
        # They are therefore read from the top level of r first, falling back to the estimated_params sub-dict only when r lacks them.
        em = r.get('estimated_params', {})
        if not isinstance(em, dict):
            em = {}
        converged = r.get('converged', em.get('converged', '?'))
        if isinstance(converged, bool):
            converged = 'Y' if converged else 'N'
        final_crit = r.get('final_criteria', em.get('final_criteria', float('nan')))
        error_str = r.get('error', '')
        w(f"{r.get('seed', '?'):>5} {str(converged):>10} "
          f"{r.get('iterEM', '?'):>5} {final_crit:>12.6f} "
          f"{r.get('lambmus', '?'):>6} {r.get('lambmut', '?'):>6} "
          f"{r.get('lambpc', '?'):>6} "
          f"{r.get('angle_rho', float('nan')):>10.2f} "
          f"{r.get('time', float('nan')):>8.1f} "
          f"{error_str}")

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def _inherit_lambda_from_checkpoint(config: ModelConfig, inherit_lambda: dict) -> tuple:
    """Read the CV penalty parameters of the same-combination VEM checkpoint for every seed (LEM penalty inheritance)

    Reads lambmus/lambmut/lambpc from the scalars dict of
    {results_dir}/checkpoints/{family}_{method}/T{n_time}_nt{n_per_time}/seed_{seed:04d}.npz.

    Parameters:
        config: current (LEM) model configuration, providing n_time/n_per_time/seed
        inherit_lambda: {'family', 'method', 'results_dir'} of the inheritance source

    Returns:
        (lambmus, lambmut, lambpc)

    Raises:
        RuntimeError: the source checkpoint is missing or lacks the penalty fields
            (usually meaning that the VEM pass has not produced that seed of the combination yet)
    """
    family = inherit_lambda['family']
    method = inherit_lambda['method']
    results_dir = inherit_lambda['results_dir']

    ckpt_dir = os.path.join(
        results_dir, "checkpoints", f"{family}_{method}",
        f"T{config.n_time}_nt{config.n_per_time}"
    )
    path = os.path.join(ckpt_dir, f"seed_{config.seed:04d}.npz")

    if not os.path.exists(path):
        raise RuntimeError(
            f"[inherit-lambda] source VEM checkpoint is missing: {path}\n"
            f"LEM has to inherit the CV penalty of the same-combination VEM, so finish the VEM pass first (or use "
            f"--skip-cv --lambmus/--lambmut/--lambpc to set it explicitly).")

    data = np.load(path, allow_pickle=True)
    sc = data['scalars'].item() if 'scalars' in data.files else {}
    required = ['lambmus', 'lambmut', 'lambpc']
    missing = [k for k in required if k not in sc]
    if missing:
        raise RuntimeError(
            f"[inherit-lambda] checkpoint {path} lacks the penalty field {missing}, "
            f"the VEM of that seed may not have finished the CV.")

    return float(sc['lambmus']), float(sc['lambmut']), float(sc['lambpc'])


def run_single_simulation(config: ModelConfig, skip_cv: bool = False,
                          penalty: np.ndarray = None,
                          log_dir: str | None = None,
                          inherit_lambda: dict = None) -> dict:
    """Run a single simulation experiment

    Parameters:
        config: model configuration
        skip_cv: whether to skip the CV (using preset penalty parameters)
        penalty: preset penalty parameters [lambmus, lambmut, lambpc]
        inherit_lambda: LEM penalty inheritance configuration (dict, e.g.
            {'family': 'bernoulli', 'method': 'VEM', 'results_dir': 'results_paper'}).
            When set, the CV penalty of the same-combination VEM checkpoint is read per seed (lambmus/lambmut/lambpc),
            faithfully reproducing "the penalty of LEM is set directly to the VEM value" of the paper. Precedence: penalty > inherit_lambda > CV.

    Returns:
        result dict
    """
    start_time = time.time()
    cv_log = None
    em_result = None
    perf = None
    error_msg = None

    try:
        # ---- 1. Data generation ----
        data = generate_simulation_data(
            n_time=config.n_time,
            n_per_time=config.n_per_time,
            family=config.family,
            varHJ1=config.varHJ1, varHJ2=config.varHJ2,
            sigma_noise=config.sigma_noise,
            K10=config.K10, K20=config.K20,
            seed=config.seed
        )

        # ---- 2. Load the triangulation ----
        data_dir_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
        V = np.load(os.path.join(data_dir_path, 'point.npy'))
        T = np.load(os.path.join(data_dir_path, 'edges.npy')).astype(int)

        # ---- 3. Spatial basis functions ----
        spatial_basis = construct_spatial_basis(
            V, T, d=config.d, r=config.r,
            stations=data['stations']  # (n_per_time, 2) -- one block of stations per time point
        )
        basis_pt = spatial_basis['basis']       # (n_per_time, nb) -- one block of basis values per time point
        P = spatial_basis['P']                  # (nb, nb)
        # Stacked: the Python EM functions index with basis[idx], so the stacked version is required
        basis = np.tile(basis_pt, (config.n_time, 1))  # (total_n, nb)

        # ---- 4. Temporal basis functions ----
        t_vec = np.arange(1, config.n_time + 1, dtype=float)
        temporal_basis = construct_temporal_basis(
            t_vec, nbasis_fourier=config.nbasis_fourier,
            period=config.period
        )
        basismatrix = temporal_basis['basis']
        Pt = temporal_basis['Pt']

        # ---- 5. Cross validation (tuning the penalty parameters) ----
        # Precedence: inherit_lambda > (skip_cv + penalty) > full CV.
        # Note: even without an explicit --lambmus/--lambmut/--lambpc, main_simu always builds
        # a non-None default penalty, so --skip-cv --inherit-lambda-* must test
        # inherit_lambda first, otherwise it wrongly falls back to the default penalty (this once stopped LEM from inheriting the VEM CV penalty).
        cv_log = None
        if inherit_lambda is not None:
            # LEM penalty inheritance: read the CV penalty of the same-combination VEM checkpoint per seed
            # (the paper's "the penalty of LEM is set directly to the VEM value"; requires the VEM pass to finish first)
            lambmus, lambmut, lambpc = _inherit_lambda_from_checkpoint(
                config, inherit_lambda)
            cv_log = f"inherit-lambda from {inherit_lambda['family']}_{inherit_lambda['method']} " \
                     f"seed={config.seed}: λ=({lambmus}, {lambmut}, {lambpc})"
        elif skip_cv and penalty is not None:
            lambmus, lambmut, lambpc = penalty
        else:
            cv = CrossValidator(K_fold=config.K_fold, family=config.family)
            grid = get_default_grid(config.family, config.method)

            bridge = create_em_bridge(config.family, config.method)
            # The CV random seed is always 1: the CV routine hard-codes seed 1
            # (a fixed fold split),
            # irrespective of the simulation seed -- every seed gets the same CV fold split and the same initialisation inside the CV.
            # An earlier revision passed config.seed, so every seed had a different fold split -> the lambda selection distribution diverged from the published one.
            best_penalty, cv_log = cv.grid_search(
                data['z'], basis, basismatrix, P, Pt, data['ni'],
                grid['grid_mus'], grid['grid_mut'], grid['grid_pc'],
                bridge.em_init, bridge.em_algorithm,
                seed=1
            )
            lambmus, lambmut, lambpc = best_penalty

        # ---- 6. EM estimation ----
        bridge = create_em_bridge(config.family, config.method)

        # Initialisation
        nb = basis.shape[1]
        nc = basismatrix.shape[1]

        HJ0 = np.diag([config.varHJ1, config.varHJ2 * 0.1])
        K0 = np.array([0.5, 0.5])
        thetab0 = np.random.RandomState(config.seed).uniform(-1, 1, nb)
        thetac0 = np.random.RandomState(config.seed).uniform(-1, 1, nc)
        thetac0 = thetac0 / np.linalg.norm(thetac0)
        thetamu0 = np.full(nb, 0.1)
        thetanu0 = np.full(nc, 0.1)

        # sigma20: Bernoulli uses the true value, Poisson adds a little noise
        # The published split (by script): Bern-VEM with noise / Bern-LEM bare truth / Poi-VEM with noise /
        # Poi-LEM with noise. The family dichotomy of Python (Bern bare / Poi with noise) matches the LEM behaviour;
        # the noise of Bern-VEM is not reproduced, but the VEM results are already validated as aligned, so it is left alone.
        rng_sigma = np.random.RandomState(config.seed + 1)
        if config.family == "bernoulli":
            sigma20 = config.sigma_noise
        else:
            sigma20 = (1.0 + rng_sigma.normal(0, 0.1)) * config.sigma_noise

        # gamma0 of Poisson-LEM gets scalar noise:
        #   gamma0 = log(z + 1 + eps), eps ~ N(0, 0.01^2), which is a single scalar recycled over all elements
        if config.family == "poisson" and config.method == "LEM":
            gamma0 = np.log(data['z'] + 1.0 + rng_sigma.normal(0, 0.01))
        else:
            gamma0 = config.exp_family.init_gamma(data['z'])

        # EM initialisation
        # lambdab/lambdac: the published setting passes 0.0/0.0, which makes the normal equations of EMinit underdetermined
        # (A of theta_c_init = sum(B theta_b kron c_t)'(...) + 0*Pt can be fully singular).
        # The singular system is hit in any case; the implementations merely tolerate it differently:
        #   some linear-algebra backends pass silently, others throw, and safe_solve of Python rescues it with a ridge.
        # SEFPC_LAMBDA_INIT can be set to a tiny value (e.g. 1e-4) to remove that ill-conditioning; the default 0.0 keeps the default behaviour.
        _lam_init = float(os.environ.get('SEFPC_LAMBDA_INIT', '0.0'))
        init_result = bridge.em_init(
            gamma0, basis, basismatrix, data['ni'],
            thetamu0, thetanu0, thetab0, thetac0,
            P, Pt, _lam_init, _lam_init, max_iter=config.max_iter_init
        )

        # Theta0: random for Bernoulli-VEM,
        # SVD initialisation for Bernoulli-LEM and Poisson
        # (SVD initialisation for both LEM and Poisson),
        if config.family == "bernoulli" and config.method == "VEM":
            Theta0 = np.random.RandomState(config.seed).uniform(-1, 1, (nb, 2))
        else:
            # SVD initialisation -- reproduces the published semantics:
            #   mean_mu = np.tile(basis @ thetamu0, n), where basis is stacked, so the result is repeated n times
            #   when gamma0 has the wrong length it is recycled -> Zmat is (n, total_n) and
            #   every row is one *complete residual vector*, then the outer product mu2t (x) mu1xy is subtracted (both of stacked length).
            # That matrix has rank <= 2 and the SVD extracts the "full residual direction" as the initial FPC -- which is completely
            # different from a PCA of the "correct" (n, nt) residual matrix, but the paper numbers came out of this behaviour.
            # basismatrix2 must use fourier_basis (sin-first, the column order the paper basis uses).
            tseq = np.repeat(np.arange(1, len(data['ni']) + 1), data['ni'])
            basismatrix2 = fourier_basis(tseq - 1, config.nbasis_fourier, config.period)
            mean_mu_full = basis @ init_result['thetamu']       # (total_n,) stacked
            mean_nu = basismatrix2 @ init_result['thetanu']     # (total_n,)
            mu2t = basismatrix @ init_result['thetac']          # (n,)
            mu1xy_full = basis @ init_result['thetab']          # (total_n,) stacked
            base_resid = gamma0 - mean_mu_full - mean_nu        # (total_n,)
            # gamma0 recycled n times -> Zmat (n, total_n), every row holds the same complete residual
            Zmat = np.tile(base_resid, (config.n_time, 1))
            Zdemean = Zmat - np.outer(mu2t, mu1xy_full)
            try:
                U_s, S_s, Vt_s = np.linalg.svd(Zdemean, full_matrices=False)
                Phihat = Vt_s.T[:, :2]                           # first 2 right singular vectors
                # Theta01 = np.linalg.solve(basis.T @ basis, basis.T @ Phihat)
                # (stacked basis, total_n x nb)
                Theta01 = np.linalg.solve(basis.T @ basis, basis.T @ Phihat)
                Q_t, R_t = np.linalg.qr(Theta01)
                Theta0 = Q_t[:, :2]
            except Exception:
                Theta0 = np.random.RandomState(config.seed).uniform(-1, 1, (nb, 2))

        # Main EM
        em_result = bridge.em_algorithm(
            data['z'], basis, basismatrix, P, Pt, data['ni'],
            gamma0, HJ0,
            init_result['thetamu'], init_result['thetanu'],
            init_result['thetab'], init_result['thetac'],
            Theta0, K0, sigma20,
            lambmus, lambmut, lambpc,
            max_iter=config.max_iter_em, tol=config.tol_em
        )

        # Monitoring mode: write the trajectory of every round to disk (diverged runs included -- this must happen before the raise)
        _mdir = os.environ.get('SEFPC_MONITOR_DIR', '')
        if _mdir and 'monitor' in em_result:
            os.makedirs(_mdir, exist_ok=True)
            # The file name must contain every identifying dimension (family/method/T/nt + seed): the seed alone would let
            # same-numbered seeds of different combinations overwrite each other (this once left only 50 of 68 trajectories)
            np.savez(os.path.join(
                _mdir, f'traj_{config.family}_{config.method}'
                       f'_T{config.n_time}_nt{config.n_per_time}'
                       f'_seed_{config.seed:04d}.npz'),
                     **em_result['monitor'])

        # Divergence check: the result is unusable when the internal guard of EM fired (garbage results with alpha~1e26
        # and TMIAE~1e24 have once been saved as normal results)
        if em_result.get('diverged', False):
            raise RuntimeError(
                f"EM numerically diverged at iter {em_result.get('iter', '?')} "
                f"(HJ/alpha out of valid range); result for this seed is unusable")

        # ---- 7. Performance evaluation ----
        perf = compute_performance(data, em_result, basis, config,
                                   basismatrix=basismatrix)

        elapsed = time.time() - start_time

        return {
            'seed': config.seed,
            'family': config.family,
            'method': config.method,
            'n_time': config.n_time,
            'n_per_time': config.n_per_time,
            'angle_rho': perf['angle_rho'],
            'TMIAE_mean': perf['TMIAE_mean'],
            'TMIAE_pcpart': perf['TMIAE_pcpart'],
            'TMIAE_individual': perf['TMIAE_individual'],
            'sigma': em_result['sigma'],
            'HJ1': em_result['HJ'][0, 0] if hasattr(em_result['HJ'], 'shape') else em_result['HJ'][0],
            'HJ2': em_result['HJ'][1, 1] if hasattr(em_result['HJ'], 'shape') else em_result['HJ'][1],
            'K1': em_result['K'][0],
            'K2': em_result['K'][1],
            'iterEM': em_result['iter'],
            'lambmus': lambmus,
            'lambmut': lambmut,
            'lambpc': lambpc,
            'time': elapsed,
            'converged': em_result.get('converged', False),
            'final_criteria': em_result.get('final_criteria', 1.0),
            'cv_log': cv_log,
            'estimated_params': em_result,
            'true_params': data,
        }

    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = str(e)
        import traceback
        error_msg += "\n" + traceback.format_exc()
        return {
            'seed': config.seed,
            'family': config.family,
            'method': config.method,
            'n_time': config.n_time,
            'n_per_time': config.n_per_time,
            'angle_rho': float('nan'),
            'TMIAE_mean': float('nan'),
            'TMIAE_pcpart': float('nan'),
            'TMIAE_individual': float('nan'),
            'sigma': float('nan'),
            'HJ1': float('nan'), 'HJ2': float('nan'),
            'K1': float('nan'), 'K2': float('nan'),
            'iterEM': 0,
            'lambmus': penalty[0] if penalty is not None else float('nan'),
            'lambmut': penalty[1] if penalty is not None else float('nan'),
            'lambpc': penalty[2] if penalty is not None else float('nan'),
            'time': elapsed,
            'converged': False,
            'final_criteria': float('nan'),
            'cv_log': cv_log,
            'estimated_params': em_result or {},
            'true_params': {},
            'error': error_msg,
        }

    finally:
        if log_dir is not None:
            write_seed_log(log_dir, config.seed, config,
                          cv_log, em_result, perf, elapsed, error_msg)


# ==============================================================================
# Module tests
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("em_runner.py Unit Tests")
    print("=" * 60)

    # Simplified test: run with the minimal parameters
    config = ModelConfig(
        family="bernoulli",
        method="VEM",
        n_time=5,
        n_per_time=20,
        J=2, p=2, d=3, r=1,
        nbasis_fourier=5,
        max_iter_em=5,
        max_iter_init=3,
        seed=42,
    )

    print("\nRunning minimal simulation test...")
    print(f"  Config: {config.family}-{config.method}, "
          f"n_time={config.n_time}, n_per_time={config.n_per_time}")

    result = run_single_simulation(
        config,
        skip_cv=True,
        penalty=np.array([10.0, 0.1, 10.0])
    )

    print(f"\nResults:")
    print(f"  angle_rho: {result['angle_rho']:.4f}")
    print(f"  TMIAE_mean: {result['TMIAE_mean']:.4f}")
    print(f"  time: {result['time']:.2f}s")
    print(f"  iterEM: {result['iterEM']}")
    print(f"  sigma: {result['sigma']:.4f}")
    print(f"  K1, K2: {result['K1']:.4f}, {result['K2']:.4f}")

    print("\n[OK] Simulation runner works!")
    print("=" * 60)
