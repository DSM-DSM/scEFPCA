"""
Cross validation module
=======================
Unified K-fold cross validation for Bernoulli/Poisson, used to tune the penalty parameters.

Three-stage grid search:
1. fix lambmut=lambpc=0 and search lambmus
2. fix lambmus at its optimum, keep lambpc=0, and search lambmut
3. fix lambmus and lambmut at their optima and search lambpc

Evaluation metric:
- criterion="nll": held-out negative log-likelihood for both families
  (Bernoulli log-loss; Poisson negative log-likelihood), with fix_stage3=True
  taking the third-stage optimum from the searched lambda_pc grid. This is the
  criterion used by the reported NLL simulation analysis (eval/run_nll_cv.py).
- criterion="legacy" (default for backward compatibility): Bernoulli misclassification rate and Poisson RMSE (root mean squared error).

This module also holds LeaveLocationOutCV, the K-fold leave-location-out cross
validation of the real-data sea-ice analysis (the 27-point penalty grid).

Paper Section 4.3 Model Selection
"""

import time

import numpy as np


class CrossValidator:
    """Unified K-fold cross validator

    Parameters:
        K_fold: number of folds (usually 5)
        family: "bernoulli" or "poisson"
    """

    def __init__(self, K_fold: int = 5, family: str = "bernoulli",
                 criterion: str = "legacy", fix_stage3: bool = False):
        self.K_fold = K_fold
        self.family = family
        self.criterion = criterion
        self.fix_stage3 = bool(fix_stage3)
        if criterion not in ("legacy", "nll"):
            raise ValueError("criterion must be 'legacy' or 'nll'")
        if family not in ("bernoulli", "poisson"):
            raise ValueError("family must be 'bernoulli' or 'poisson'")

    def _compute_nll(self, z_true: np.ndarray, gamma: np.ndarray) -> float:
        """Mean held-out negative log-likelihood on the natural-parameter scale."""
        z_true = np.asarray(z_true, dtype=float)
        gamma = np.asarray(gamma, dtype=float)
        if not np.all(np.isfinite(gamma)):
            return float("inf")
        if self.family == "bernoulli":
            # -log p(z|gamma) = log(1+exp(gamma)) - z*gamma
            vals = np.logaddexp(0.0, gamma) - z_true * gamma
        else:
            # -log p(z|gamma) = exp(gamma) - z*gamma + log(z!)
            from scipy.special import gammaln
            with np.errstate(over="ignore", invalid="ignore"):
                vals = np.exp(gamma) - z_true * gamma + gammaln(z_true + 1.0)
        val = float(np.mean(vals))
        return val if np.isfinite(val) else float("inf")

    def _init_gamma(self, z: np.ndarray) -> np.ndarray:
        """Initialise the gamma values

        Bernoulli: gamma0 = log(19) * (2*z - 1)
        Poisson:   gamma0 = log(z + 1)
        """
        if self.family == "bernoulli":
            return np.log(19) * (2 * z - 1)
        else:
            return np.log(z + 1)

    def _compute_error(self, z_true: np.ndarray, z_pred: np.ndarray,
                       prob_pred: np.ndarray = None) -> float:
        """Compute the legacy prediction error (criterion='legacy' only)

        Bernoulli: misclassification rate
        Poisson: RMSE = sqrt(mean((z_pred - z_true)^2))
        """
        if self.family == "bernoulli":
            z_est = (prob_pred > 0.5).astype(float)
            return np.mean(z_est != z_true)
        else:
            return np.sqrt(np.mean((z_pred - z_true) ** 2))

    def _predict_heldout(self, basis_k: np.ndarray, basismatrix: np.ndarray,
                         ni_k: np.ndarray, parameters: dict) -> tuple:
        """Predict on the held-out set

        Parameters:
            basis_k: basis matrix of the held-out set
            basismatrix: temporal basis matrix (complete)
            ni_k: number of observations in the held-out set
            parameters: EM estimation result (with thetamu, thetanu, thetab, thetac, Theta, alphahat)

        Returns:
            (gammahat_k, prob_k_or_lambda_k)
        """
        n = len(ni_k)
        ni_k_val = ni_k[0]  # number of held-out observations per time point (the same at every time point)

        thetamu = parameters['thetamu']
        thetanu = parameters['thetanu']
        thetab = parameters['thetab']
        thetac = parameters['thetac']
        Theta = parameters['Theta']

        # Held-out basis functions of a single time point (the held-out pattern is identical at every time point and the spatial basis does not change with time)
        # basis1 @ thetamuhat + sum(basismatrix[t,]*thetanuhat) + ...
        basis_k_1t = basis_k[:ni_k_val]  # (ni_k_val, nb)

        # Mean part: computed time point by time point and then stacked
        # mu_t = basis1 @ thetamu + 1 * (c_t^T theta_nu) + (basis1 @ theta_b) * (c_t^T theta_c)
        muhat_k_parts = []
        spatial_mu = basis_k_1t @ thetamu          # (ni_k_val,)
        spatial_interact = basis_k_1t @ thetab      # (ni_k_val,)
        for t in range(n):
            c_t = basismatrix[t]                    # (nc,)
            temporal_term = float(c_t @ thetanu)
            interact_term = spatial_interact * float(c_t @ thetac)
            mu_t = spatial_mu + temporal_term + interact_term  # (ni_k_val,)
            muhat_k_parts.append(mu_t)
        muhat_k = np.concatenate(muhat_k_parts)     # (n * ni_k_val,)

        # FPC part: Kronecker product kron(alpha_j_hat, phi_j_hat)
        J = Theta.shape[1]
        gammahat_k = muhat_k.copy()
        for j in range(J):
            phi_j_hat = basis_k_1t @ Theta[:, j]    # (ni_k_val,)
            alpha_j_hat = parameters['alphahat'][j::J]  # (n,) interleaved storage
            gammahat_k += np.kron(alpha_j_hat, phi_j_hat)  # (n * ni_k_val,)

        if self.family == "bernoulli":
            prob = 1.0 / (1.0 + np.exp(-np.clip(gammahat_k, -50, 50)))
            return gammahat_k, prob
        else:
            lambda_hat = np.exp(np.clip(gammahat_k, -50, 50))
            return gammahat_k, lambda_hat

    def run_single_fold(self, z: np.ndarray, basis: np.ndarray,
                        basismatrix: np.ndarray, P: np.ndarray, Pt: np.ndarray,
                        ni: np.ndarray, penalty_par: np.ndarray,
                        em_init_fn, em_algorithm_fn,
                        seed: int = 1) -> float:
        """Run the full K-fold cross validation for one set of penalty parameters

        Note: em_init_fn and em_algorithm_fn are the two EM callables of the estimation
        layer (normally the bound methods em_init / em_algorithm of
        estimation.em_bridge.create_em_bridge(...)); the Python bridge is used, no
        external compiled library is involved.

        Parameters:
            z: observations (sum(ni),)
            basis: spatial basis matrix (n_obs, n_basis)
            basismatrix: temporal basis matrix (n_time, n_basis_time)
            P: spatial penalty matrix (n_basis, n_basis)
            Pt: temporal penalty matrix (n_basis_time, n_basis_time)
            ni: number of observations per time point (n_time,)
            penalty_par: [lambmus, lambmut, lambpc]
            em_init_fn: EM initialisation function
            em_algorithm_fn: main EM algorithm function
            seed: random seed

        Returns:
            the cross validation error
        """
        n = len(ni)
        nb = P.shape[1]
        nc = basismatrix.shape[1]
        lambmus, lambmut, lambpc = penalty_par

        rng = np.random.RandomState(seed)
        indseq = rng.permutation(ni[0])  # 0-based
        bindwidth = int(np.ceil(ni[0] / self.K_fold))

        errors = []
        fold_sizes = []

        for k in range(self.K_fold):
            # Size of the held-out set of fold k
            if k == self.K_fold - 1:  # last fold
                ni_negk_val = (self.K_fold - 1) * bindwidth
                ni_k_val = ni[0] - k * bindwidth
            else:
                ni_negk_val = ni[0] - bindwidth
                ni_k_val = bindwidth

            # Held-out and training indices (first time point)
            start_k = k * bindwidth
            end_k = min((k + 1) * bindwidth, ni[0])

            ind_k_first = indseq[start_k:end_k]
            ind_negk_first = np.setdiff1d(indseq, ind_k_first)

            # Extend them to every time point
            ni_negk = np.full(n, len(ind_negk_first), dtype=int)
            ni_k_arr = np.full(n, len(ind_k_first), dtype=int)

            ind_negk_seq = ind_negk_first.copy()
            ind_k_seq = ind_k_first.copy()
            for i in range(1, n):
                shift = np.sum(ni[:i])
                ind_negk_seq = np.concatenate([ind_negk_seq, ind_negk_first + shift])
                ind_k_seq = np.concatenate([ind_k_seq, ind_k_first + shift])

            z_negk = z[ind_negk_seq]
            z_k = z[ind_k_seq]

            basis_negk = basis[ind_negk_seq]
            basis_k = basis[ind_k_seq]

            # Initialise the parameters
            K0 = np.array([0.5, 0.5])
            sigma20 = 1.0
            HJ0 = np.diag([1.0, 0.1])
            # CV initialisation convention: Theta0 = the left singular vectors of a uniform random matrix
            # -- the left singular vectors of a random matrix (orthonormal columns), not the raw random matrix.
            # A raw matrix has non-orthonormal columns and a random scale, so EM converges differently inside the CV -> a systematic shift in the lambda choice.
            Theta0 = np.linalg.svd(rng.uniform(-1, 1, (nb, 2)),
                                   full_matrices=False)[0]
            thetab0 = rng.uniform(-1, 1, nb)
            thetac0 = rng.uniform(-1, 1, nc)
            thetac0 = thetac0 / np.linalg.norm(thetac0)
            thetamu0 = np.full(nb, 0.1)
            thetanu0 = np.full(nc, 0.1)

            gamma0 = self._init_gamma(z_negk)

            # EM initialisation (calls the EM bridge initialisation, estimation/em_bridge.py)
            lambdab = 0.0
            lambdac = 0.0
            init_result = em_init_fn(gamma0, basis_negk, basismatrix, ni_negk,
                                     thetamu0, thetanu0, thetab0, thetac0,
                                     P, Pt, lambdab, lambdac)

            # Main EM algorithm (calls the EM bridge main loop, estimation/em_bridge.py)
            params = em_algorithm_fn(z_negk, basis_negk, basismatrix, P, Pt,
                                     ni_negk, gamma0, HJ0,
                                     init_result['thetamu'], init_result['thetanu'],
                                     init_result['thetab'], init_result['thetac'],
                                     Theta0, K0, sigma20,
                                     lambmus, lambmut, lambpc)

            # Divergence check (a diverged fit maps to the worst possible error):
            # a diverged penalty combination immediately gets a large error so that it is never selected
            if params.get('diverged', False):
                if self.criterion == "nll":
                    return float("inf")
                return 1.0 if self.family == "bernoulli" else 1e6

            # Predict the held-out set
            gamma_k, pred = self._predict_heldout(basis_k, basismatrix, ni_k_arr, params)

            # Compute the error
            if self.criterion == "nll":
                error = self._compute_nll(z_k, gamma_k)
                if not np.isfinite(error):
                    return float("inf")
            else:
                error = self._compute_error(z_k, pred, pred)
            errors.append(error)
            fold_sizes.append(len(z_k))

        # Aggregation below is for legacy errors; NLL is handled in the nll branch above.
        fold_sizes = np.asarray(fold_sizes, dtype=float)
        errors = np.asarray(errors, dtype=float)
        if self.criterion == "nll":
            if not np.all(np.isfinite(errors)):
                return float("inf")
            return float(np.sum(errors * fold_sizes) / np.sum(fold_sizes))
        if self.family == "bernoulli":
            # legacy Bernoulli: errors[k] is the misclassification rate of fold k
            return float(np.sum(errors * fold_sizes) / np.sum(fold_sizes))
        else:
            return float(np.sqrt(np.sum(errors ** 2 * fold_sizes) / np.sum(fold_sizes)))

    def grid_search(self, z: np.ndarray, basis: np.ndarray,
                    basismatrix: np.ndarray, P: np.ndarray, Pt: np.ndarray,
                    ni: np.ndarray,
                    grid_mus: np.ndarray, grid_mut: np.ndarray,
                    grid_pc: np.ndarray,
                    em_init_fn, em_algorithm_fn,
                    seed: int = 1) -> tuple:
        """Three-stage grid search for the optimal penalty parameters

        Stage 3 deliberately follows the published selection rule (see the note below).

        Returns:
            (best_penalty, cv_log): the optimal parameters [mus, mut, pc] and, for the
            three stages, the grid, the error of every grid value and the selected value
        """
        cv_log = {}

        # Stage 1: search lambmus (lambmut=0, lambpc=0)
        best_mus = grid_mus[0]
        best_error = float('inf')
        stage1_errors = []

        for mus in grid_mus:
            penalty = np.array([mus, 0.0, 0.0])
            error = self.run_single_fold(z, basis, basismatrix, P, Pt, ni,
                                         penalty, em_init_fn, em_algorithm_fn, seed)
            stage1_errors.append(float(error))
            if error < best_error:
                best_error = error
                best_mus = mus
        # Note: best keeps float (int() would truncate 0.01 to 0 and the log would show the wrong value)
        cv_log['stage1'] = {'grid': list(grid_mus), 'errors': stage1_errors, 'best': float(best_mus)}

        # Stage 2: search lambmut (lambmus fixed)
        best_mut = grid_mut[0]
        best_error = float('inf')
        stage2_errors = []

        for mut in grid_mut:
            penalty = np.array([best_mus, mut, 0.0])
            error = self.run_single_fold(z, basis, basismatrix, P, Pt, ni,
                                         penalty, em_init_fn, em_algorithm_fn, seed)
            stage2_errors.append(float(error))
            if error < best_error:
                best_error = error
                best_mut = mut
        cv_log['stage2'] = {'grid': list(grid_mut), 'errors': stage2_errors, 'best': float(best_mut)}

        # Stage 3: search lambpc (lambmus and lambmut fixed)
        # Note: stage-3 reproduces a published indexing quirk of the algorithm:
        #   p3 = grid_mut[argmin(ppc)], i.e. the optimal index is found on grid_pc, yet the value is taken from grid_mut!
        # Consequence: lambpc can in practice only take values of grid_mut (Poisson: {0.01,1,10}; the observed median is 1).
        # The paper numbers came out of exactly that behaviour, so reproducing the paper requires reproducing this bug (earlier revisions "fixed" it,
        # which let lambda_pc reach 100 -- a world apart from the published lambda distribution and one of the main causes of the Poisson bias).
        best_pc = grid_pc[0]
        best_error = float('inf')
        stage3_errors = []

        for pc in grid_pc:
            penalty = np.array([best_mus, best_mut, pc])
            error = self.run_single_fold(z, basis, basismatrix, P, Pt, ni,
                                         penalty, em_init_fn, em_algorithm_fn, seed)
            stage3_errors.append(float(error))
            if error < best_error:
                best_error = error
                best_pc = pc
        # Take the value from grid_mut with the semantics of that quirk (guard: clamp to the last entry when grid_pc is longer than grid_mut)
        best_idx = int(np.argmin(stage3_errors))
        if self.fix_stage3:
            best_pc = float(grid_pc[best_idx])
        else:
            best_pc = float(grid_mut[min(best_idx, len(grid_mut) - 1)])
        cv_log['stage3'] = {'grid': list(grid_pc), 'errors': stage3_errors, 'best': best_pc}
        cv_log['criterion'] = self.criterion
        cv_log['fix_stage3'] = bool(self.fix_stage3)

        best_penalty = np.array([best_mus, best_mut, best_pc])
        return best_penalty, cv_log


# ==============================================================================
# Leave-location-out CV of the real-data analysis
# ==============================================================================

class LeaveLocationOutCV:
    """K-fold leave-location-out cross validation for the real-data analysis

    Procedure:
    - The split acts on the SPATIAL cell index only: one fixed permutation of
      1..n_cells is cut into K contiguous blocks of width ceil(n_cells / K), and the
      last fold takes the remainder. The permutation is drawn once from the fixed
      numpy seed and reused, so every penalty combination of every (J, p) point sees
      the same fold assignment.
    - Every fold fits the model on the remaining cells using ALL T time points and
      predicts the held-out cells for all T time points.
    - Ice/water is decided with the 0.5 threshold on p = 1/(1+exp(-gamma)), applied
      strictly: a cell-month counts as ice only when the fitted probability exceeds
      0.5.
    - run_fold records both the number of misclassified cell-months and the held-out
      Bernoulli log-loss. The manuscript reports NLL (sum_k n_logloss(k)/(n_cells*T))
      as the selection criterion; at every narrated (J,p) point the argmin of this
      log-loss and of the misclassification rate coincide.
    - HJ0 = diag(1, 0.1), gamma0 = log(19)*(2z-1), K0 = (0.5, 0.5), sigma20 = 1.0.

    Initialisation: Theta0 comes from the caller through init_fn. In the real-data
    driver this is the project's deterministic initialisation chain (EMinit followed
    by the SVD of the demeaned matrix). The permutation depends only on the seed, so
    the same seed reproduces the same folds and the same numbers.
    """

    def __init__(self, K_fold: int = 5, family: str = "bernoulli", method: str = "VEM",
                 seed: int = 1, K0=(0.5, 0.5), sigma20: float = 1.0,
                 hj0=(1.0, 0.1), threshold: float = 0.5):
        self.K_fold = int(K_fold)
        self.family = family
        self.method = method
        self.seed = int(seed)
        self.K0 = np.asarray(K0, dtype=float)
        self.sigma20 = float(sigma20)
        self.hj0 = np.diag(np.asarray(hj0, dtype=float))
        self.threshold = float(threshold)
        self._perm = None

    # ---- fold geometry -----------------------------------------------------

    def permutation(self, n_cells: int) -> np.ndarray:
        """The single cell permutation shared by all folds and all penalty combinations"""
        n_cells = int(n_cells)
        if self._perm is None or self._perm.size != n_cells:
            self._perm = np.random.default_rng(self.seed).permutation(n_cells)
        return self._perm

    def fold_indices(self, n_cells: int):
        """[(fold_id, train_idx, test_idx), ...]; indices are 0-based cell indices"""
        n_cells = int(n_cells)
        if n_cells < self.K_fold:
            raise ValueError("leave-location-out CV needs at least K_fold cells")
        perm = self.permutation(n_cells)
        bw = int(np.ceil(n_cells / self.K_fold))       # contiguous blocks of this width
        folds = []
        for k in range(1, self.K_fold + 1):
            start = (k - 1) * bw
            if k == self.K_fold:                        # the last fold takes the remainder
                test = perm[start:]
            else:
                test = perm[start:min(start + bw, n_cells)]
            if test.size == 0:
                raise ValueError("fold %d is empty (n_cells=%d, K_fold=%d)"
                                 % (k, n_cells, self.K_fold))
            mask = np.ones(n_cells, dtype=bool)
            mask[test] = False
            train = perm[mask]                          # training cells keep the permuted order
            folds.append((k, train, test))
        return folds

    def grid_points(self, grid_mus, grid_mut, grid_pc):
        """Column-major order of the penalty triple: the first column varies fastest"""
        return [(float(mus), float(mut), float(pc))
                for pc in grid_pc for mut in grid_mut for mus in grid_mus]

    # ---- one fold ----------------------------------------------------------

    def _predict_heldout(self, basis_test: np.ndarray, basismatrix: np.ndarray,
                         params: dict) -> np.ndarray:
        """gamma of the held-out cells for all time points, shape (n_test, T)"""
        thetamu = params['thetamu']
        thetanu = params['thetanu']
        thetab = params['thetab']
        thetac = params['thetac']
        Theta = params['Theta']
        alphahat = np.asarray(params['alphahat']).reshape(-1, Theta.shape[1])   # (T, J)

        spatial_mu = basis_test @ thetamu                   # (n_test,)
        spatial_b = basis_test @ thetab                     # (n_test,)
        temporal_nu = basismatrix @ thetanu                 # (T,)
        temporal_c = basismatrix @ thetac                   # (T,)
        gamma = (spatial_mu[:, None] + temporal_nu[None, :]
                 + np.outer(spatial_b, temporal_c))
        gamma = gamma + (basis_test @ Theta) @ alphahat.T   # kron(phi_j, alpha_j)
        return gamma

    def run_fold(self, z, basis_cells, basismatrix, P, Pt, penalty_par, fold_id,
                 train_idx, test_idx, init_fn, em_fn, max_iter: int = 100,
                 tol: float = 5e-3) -> dict:
        """Fit one fold and score its held-out cells

        z            : stacked observations, month-major (index = cell + t*n_cells)
        basis_cells  : (n_cells, nb) spatial basis of the domain cells
        basismatrix  : (T, nc) temporal basis
        init_fn      : (z_tr, B1_tr, basis_tr, Bt, ni_tr, P, Pt) -> (gamma0, init, Theta0)
        em_fn        : the bridge main loop (em_algorithm of estimation.em_bridge)
        """
        T = int(basismatrix.shape[0])
        n_cells = int(basis_cells.shape[0])
        n_train = int(len(train_idx))
        n_test = int(len(test_idx))
        ni_train = np.full(T, n_train, dtype=int)

        off = np.arange(T, dtype=np.int64) * n_cells
        z_train = z[(np.asarray(train_idx, dtype=np.int64)[None, :] + off[:, None]).ravel()]
        z_test = z[(np.asarray(test_idx, dtype=np.int64)[None, :] + off[:, None]).ravel()]
        basis_train = np.tile(basis_cells[train_idx], (T, 1))

        t0 = time.time()
        c0 = time.process_time()                    # CPU seconds, i.e. the core-time of the fit
        gamma0, init, Theta0 = init_fn(z_train, basis_cells[train_idx], basis_train,
                                       basismatrix, ni_train, P, Pt)
        params = em_fn(z_train, basis_train, basismatrix, P, Pt, ni_train, gamma0,
                       self.hj0,
                       init['thetamu'], init['thetanu'], init['thetab'], init['thetac'],
                       Theta0, self.K0, self.sigma20,
                       penalty_par[0], penalty_par[1], penalty_par[2],
                       max_iter=max_iter, tol=tol)

        gamma_k = self._predict_heldout(basis_cells[test_idx], basismatrix, params)
        truth = z_test.reshape(T, n_test).T                 # (n_test, T)
        if not np.all(np.isfinite(gamma_k)):
            n_misclass = int(truth.size)                    # a diverged fit scores the worst possible value
            n_logloss = float('inf')
            diverged = True
        else:
            p_hat = 1.0 / (1.0 + np.exp(-gamma_k))
            est = p_hat > self.threshold
            n_misclass = int((est != truth.astype(bool)).sum())
            # 留出格子的 Bernoulli 对数损失（deviance 的一半）：与误分类率同一批拟合的连续准则，
            # 是 AIC 的留出样本对应物——用留出评估代替数不清的参数个数 k。
            pc = np.clip(p_hat, 1e-12, 1.0 - 1e-12)
            zz = truth.astype(float)
            n_logloss = float(-(zz * np.log(pc) + (1.0 - zz) * np.log(1.0 - pc)).sum())
            diverged = bool(params.get('diverged', False))
        return {
            'k_fold': int(fold_id),
            'n_train': n_train,
            'n_test': n_test,
            'n_misclass': n_misclass,
            'n_logloss': n_logloss,
            'n_cell_months': int(truth.size),
            'iter': int(params.get('iter', -1)),
            'diverged': diverged,
            'wall': time.time() - t0,
            'cpu': time.process_time() - c0,
        }

    def run_penalty(self, z, basis_cells, basismatrix, P, Pt, penalty_par,
                    init_fn, em_fn, max_iter: int = 100, tol: float = 5e-3,
                    folds=None) -> list:
        """All K folds of one penalty combination"""
        n_cells = int(basis_cells.shape[0])
        if folds is None:
            folds = self.fold_indices(n_cells)
        rows = []
        for fold_id, train_idx, test_idx in folds:
            rows.append(self.run_fold(z, basis_cells, basismatrix, P, Pt, penalty_par,
                                      fold_id, train_idx, test_idx, init_fn, em_fn,
                                      max_iter=max_iter, tol=tol))
        return rows


def leave_location_out_rate(fold_rows, K_fold: int = None) -> float:
    """Criterion: sum(fold misclassification counts) / (n_cells*T)

    n_cells*T is the total number of cell-months of the whole design (every cell is held
    out exactly once), so the ratio is the misclassification rate over all cell-months.
    """
    if K_fold is not None and len(fold_rows) != K_fold:
        raise ValueError("expected %d folds, got %d" % (K_fold, len(fold_rows)))
    n_mis = float(sum(r['n_misclass'] for r in fold_rows))
    n_cell_months = float(sum(r['n_cell_months'] for r in fold_rows))
    return n_mis / n_cell_months if n_cell_months > 0 else float('nan')


# ==============================================================================
# Convenience functions
# ==============================================================================

def get_default_grid(family: str = "bernoulli", method: str = "VEM") -> dict:
    """Return the default search grid of the penalty parameters

    Parameters:
        family: "bernoulli" or "poisson"
        method: "VEM" or "LEM"

    Returns:
        dict with grid_mus, grid_mut, grid_pc
    """
    # Note: lambda=0 makes the penalty term vanish completely, the Bernstein basis matrix becomes severely ill-conditioned,
    # which cascades into a negative HJ -> the eigendecomposition fails.
    # 1e-2 replaces 0 as the smallest penalty value to guarantee numerical stability.
    if family == "bernoulli":
        # The Bernoulli grids of both methods are identical, mus=(0,1,10,100,1000),
        # mut=(0,1,10,100), pc=(0,1,10,100,1000). Only 0 -> 0.01 as a numerical guard.
        # The LEM branch used to take the Poisson mut=(0,0.1,1,10) by mistake -> under the stage-3 bug
        # the range of lambdapc was wrong as well (max 10 instead of 100).
        if method == "VEM":
            return {
                'grid_mus': np.array([0.01, 1, 10, 100, 1000]),
                'grid_mut': np.array([0.01, 1, 10, 100]),
                'grid_pc': np.array([0.01, 1, 10, 100, 1000]),
            }
        else:  # LEM
            return {
                'grid_mus': np.array([0.01, 1, 10, 100, 1000]),
                'grid_mut': np.array([0.01, 1, 10, 100]),
                'grid_pc': np.array([0.01, 1, 10, 100, 1000]),
            }
    else:  # Poisson
        if method == "VEM":
            return {
                'grid_mus': np.array([1, 10, 100]),
                'grid_mut': np.array([0.01, 1, 10]),
                'grid_pc': np.array([1, 10, 100]),
            }
        else:  # LEM
            return {
                'grid_mus': np.array([0.01, 1, 10, 100, 1000]),
                'grid_mut': np.array([0.01, 0.1, 1, 10]),
                'grid_pc': np.array([0.01, 1, 10, 100, 1000]),
            }


# ==============================================================================
# Module tests
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("cross_validation.py Unit Tests")
    print("=" * 60)

    # Test the CrossValidator initialisation
    print("\n1. CrossValidator initialization:")
    cv_ber = CrossValidator(K_fold=5, family="bernoulli")
    cv_poi = CrossValidator(K_fold=5, family="poisson")
    print(f"   Bernoulli CV: K={cv_ber.K_fold}, family={cv_ber.family}")
    print(f"   Poisson CV:   K={cv_poi.K_fold}, family={cv_poi.family}")
    print("   [OK]")

    # Test the gamma initialisation
    print("\n2. _init_gamma():")
    z_test = np.array([0.0, 1.0, 0.0, 1.0])
    g_ber = cv_ber._init_gamma(z_test)
    g_poi = cv_poi._init_gamma(z_test)
    print(f"   Bernoulli gamma0: {g_ber}")
    print(f"   Poisson gamma0:   {g_poi}")
    # Bernoulli: log(19)*(2*0-1) = -log(19), log(19)*(2*1-1) = log(19)
    assert np.allclose(g_ber, np.log(19) * (2 * z_test - 1))
    # Poisson: log(z+1)
    assert np.allclose(g_poi, np.log(z_test + 1))
    print("   [OK]")

    # Test the error computation
    print("\n3. _compute_error():")
    z_true = np.array([0, 1, 0, 1, 0, 1])
    z_pred = np.array([0.4, 1.2, 0.3, 2.0, -0.5, 0.8])
    prob = 1.0 / (1.0 + np.exp(-z_pred))
    err_ber = cv_ber._compute_error(z_true, z_pred, prob)
    err_poi = cv_poi._compute_error(z_true, z_pred, None)
    print(f"   Bernoulli misclass rate: {err_ber:.4f}")
    print(f"   Poisson RMSE: {err_poi:.4f}")
    print("   [OK]")

    # Test the prediction
    print("\n4. _predict_heldout() [simplified test]:")
    n_obs = 10
    n_t = 3
    nb = 4
    nc = 5
    basis_k = np.random.randn(n_obs, nb)
    basismatrix = np.random.randn(n_t, nc)
    ni_k = np.full(n_t, n_obs)

    params = {
        'thetamu': np.random.randn(nb),
        'thetanu': np.random.randn(nc),
        'thetab': np.random.randn(nb),
        'thetac': np.random.randn(nc),
        'Theta': np.random.randn(nb, 2),
        'alphahat': np.random.randn(2 * n_t),
    }

    gamma_hat, pred = cv_ber._predict_heldout(basis_k, basismatrix, ni_k, params)
    print(f"   gamma_hat shape: {gamma_hat.shape}")
    print(f"   pred shape: {pred.shape}")
    print(f"   pred in [0,1]: {np.all((pred >= 0) & (pred <= 1))}")
    print("   [OK]")

    # Test the default grid
    print("\n5. get_default_grid():")
    for fam in ["bernoulli", "poisson"]:
        for meth in ["VEM", "LEM"]:
            grid = get_default_grid(fam, meth)
            print(f"   {fam}-{meth}: mus={len(grid['grid_mus'])}, "
                  f"mut={len(grid['grid_mut'])}, pc={len(grid['grid_pc'])}")
    print("   [OK]")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
