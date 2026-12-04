"""
Result management module
========================
Incremental saving and checkpoint-based resume management.

Features:
- Each seed is saved as its own .npz checkpoint
- Completed seeds are detected so a run can resume where it stopped
- All results are aggregated into CSV

Paper Section 5
"""

import numpy as np
import pandas as pd
import os
import glob


class ResultManager:
    """Simulation result manager

    Parameters:
        base_dir: root directory holding the results
        family: "bernoulli" | "poisson"
        method: "VEM" | "LEM"
        n_time: number of time points
        n_per_time: number of observations per time point
    """

    def __init__(self, base_dir: str, family: str, method: str,
                 n_time: int, n_per_time: int):
        self.base_dir = base_dir
        self.family = family
        self.method = method
        self.n_time = n_time
        self.n_per_time = n_per_time

        # Create the directories
        self.checkpoint_dir = os.path.join(
            base_dir, "checkpoints", f"{family}_{method}",
            f"T{n_time}_nt{n_per_time}"
        )
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.summary_dir = os.path.join(
            base_dir, "summaries"
        )
        os.makedirs(self.summary_dir, exist_ok=True)

    def _checkpoint_path(self, seed: int) -> str:
        return os.path.join(self.checkpoint_dir, f"seed_{seed:04d}.npz")

    def get_completed_seeds(self) -> set:
        """Return the set of completed seeds"""
        pattern = os.path.join(self.checkpoint_dir, "seed_*.npz")
        files = glob.glob(pattern)
        seeds = set()
        for f in files:
            try:
                seed_num = int(os.path.basename(f).replace("seed_", "").replace(".npz", ""))
                seeds.add(seed_num)
            except ValueError:
                pass
        return seeds

    def get_log_dir(self) -> str:
        """Return the log directory path (sibling of checkpoints)"""
        log_dir = os.path.join(
            self.base_dir, "logs", f"{self.family}_{self.method}",
            f"T{self.n_time}_nt{self.n_per_time}"
        )
        return log_dir

    def _scan_checkpoints(self) -> list:
        """Load every checkpoint and return a list of result dicts (for log aggregation)"""
        seeds = sorted(self.get_completed_seeds())
        results = []
        for seed in seeds:
            data = self.load_scalars(seed)
            if data is not None:
                entry = {}
                entry['seed'] = seed
                for key in ['converged', 'final_criteria', 'iterEM',
                           'lambmus', 'lambmut', 'lambpc',
                           'angle_rho', 'TMIAE_mean', 'time', 'error']:
                    if key in data:
                        val = data[key]
                        if hasattr(val, 'item'):
                            val = val.item()
                        entry[key] = val
                results.append(entry)
        return results

    def save_checkpoint(self, seed: int, result: dict):
        """Save the result of one seed (checkpoint)

        Parameters:
            seed: random seed
            result: result dict
        """
        save_dict = {}
        for key, value in result.items():
            # NOTE: np.bool_ / np.integer / np.floating are not subclasses of Python bool/int/float,
            # so they must be listed explicitly; otherwise fields such as converged (np.bool_, from criteria<tol) are dropped silently
            if isinstance(value, (np.ndarray, list, float, int, str, bool,
                                  np.bool_, np.integer, np.floating)):
                save_dict[key] = value
            elif isinstance(value, dict):
                # Nested dict: flatten it with a key prefix
                for sub_key, sub_val in value.items():
                    if isinstance(sub_val, np.ndarray):
                        save_dict[f"{key}_{sub_key}"] = sub_val

        # Split scalars and arrays
        scalars = {}
        arrays = {}
        for k, v in save_dict.items():
            if isinstance(v, np.ndarray) and v.size > 1:
                arrays[k] = v
            else:
                scalars[k] = v

        np.savez(self._checkpoint_path(seed), scalars=scalars, **arrays)

    def load_checkpoint(self, seed: int) -> dict:
        """Load the result of one seed"""
        path = self._checkpoint_path(seed)
        if not os.path.exists(path):
            return None
        try:
            data = np.load(path, allow_pickle=True)
        except Exception as e:
            # Truncated or corrupted npz files (BadZipFile etc.) must be caught here: all callers
            # (_scan_checkpoints / aggregate_results) test for None, but without this
            # try the exception would bubble up and make the summary rebuild die on the first
            # bad file (observed 2026-09-26: a truncated file from an interrupted transfer).
            print(f"  [warn] unreadable checkpoint, skipped: {path} "
                  f"({type(e).__name__}: {e})")
            return None
        result = {}
        for key in data.files:
            if key == 'scalars':
                # save_checkpoint packs every scalar into a 'scalars' dict stored as a 0-d object array.
                # It is unpacked to the top level here so that fields such as final_criteria / converged / iterEM can be read directly;
                # otherwise _scan_checkpoints misses all of those keys and summary.log shows nan/? everywhere.
                sc = data[key].item()
                if isinstance(sc, dict):
                    result.update(sc)
            else:
                result[key] = data[key]
        return result

    def load_scalars(self, seed: int) -> dict:
        """Read only the scalars dict of a checkpoint (without decompressing any array)

        aggregate_results / robust_stats / _scan_checkpoints all need scalars only,
        but load_checkpoint also decompresses things like estimated_params_Gammahat (60000x300):
        one npz is about 145MB, so 100 seeds are about 14.5GB of wasted I/O and rebuilding
        the 40 combinations offline used to take hours.
        An npz supports lazy per-key decompression, so only the single 'scalars' entry (a few KB) is read here.

        Returns: the scalars dict; None when the file is missing or corrupted
        """
        path = self._checkpoint_path(seed)
        if not os.path.exists(path):
            return None
        try:
            with np.load(path, allow_pickle=True) as data:
                if 'scalars' not in data.files:
                    return None
                sc = data['scalars'].item()
        except Exception as e:
            print(f"  [warn] unreadable checkpoint, skipped: {path} "
                  f"({type(e).__name__}: {e})")
            return None
        return sc if isinstance(sc, dict) else None

    def aggregate_results(self) -> dict:
        """Aggregate the results of every checkpoint"""
        seeds = sorted(self.get_completed_seeds())
        if not seeds:
            return {}

        all_results = {}
        for seed in seeds:
            data = self.load_scalars(seed)
            if data is not None:
                for key, value in data.items():
                    if key not in all_results:
                        all_results[key] = []
                    val = value.item() if hasattr(value, 'item') and np.isscalar(value) else value
                    if np.isscalar(val):
                        # After unpacking the scalars, load_checkpoint mixes in non-numeric scalars
                        # (e.g. family='bernoulli', method='VEM'); those cannot be cast to float and must be skipped
                        try:
                            all_results[key].append(float(val))
                        except (ValueError, TypeError):
                            pass

        # Convert to numpy arrays
        for key in all_results:
            all_results[key] = np.array(all_results[key])

        return all_results

    def robust_stats(self) -> dict:
        """Robust summary statistics over all completed seeds

        Unlike aggregate_results() (raw mean/std), this reports in addition:
          - median / mad: robust centre and spread (MAD = median(|x - median|))
          - robust_mean: mean after dropping outliers (|x - median| > 5xMAD)
          - n_outlier / outliers: number and list of the outlier seeds

        Background: EM occasionally diverges (e.g. final_criteria never falls to tol, or alpha blows up);
        the MIAE/PA of a diverged seed then blows up mean/std (T500_nt300 seed_0053 was once seen with
        MIAE_individual around 167, pushing the std of that combination to 16.6). Robust statistics identify and report
        those seeds; when reporting in the paper, prefer robust_mean/median or state the exclusions explicitly.

        Returns: {key: {'mean','std','median','mad','robust_mean','n',
                     'n_outlier','outliers'}}
        """
        seeds = sorted(self.get_completed_seeds())
        if not seeds:
            return {}

        # Collect the numeric scalar columns seed by seed (seeds kept next to values so outliers can be traced)
        cols = {}  # key -> [(seed, value), ...]
        for seed in seeds:
            data = self.load_scalars(seed)
            if data is None:
                continue
            for key, value in data.items():
                if isinstance(value, (dict, np.ndarray)):
                    continue  # scalars only
                try:
                    v = float(value.item() if hasattr(value, 'item') else value)
                except (ValueError, TypeError):
                    continue
                cols.setdefault(key, []).append((seed, v))

        stats = {}
        for key, pairs in cols.items():
            arr = np.array([v for _, v in pairs])
            seeds_arr = np.array([s for s, _ in pairs])
            # Metrics of a diverged seed are NaN (see the numerical-divergence guard in em_runner).
            # They must be removed before the statistics: np.median/np.mean return NaN on NaN input, so
            # mad becomes NaN as well -> the mask is all False -> the whole column of statistics collapses to empty
            # (observed 2026-09: the summaries of every poisson LEM combination were empty for this reason,
            #  even though their diverged rate was only 7-15% and the data themselves were fine).
            valid = ~np.isnan(arr)
            nan_seeds = [int(s) for s in seeds_arr[~valid]]
            varr = arr[valid]
            vseeds = seeds_arr[valid]
            n_nan = int((~valid).sum())
            if varr.size == 0:
                stats[key] = {
                    'mean': float('nan'), 'std': float('nan'),
                    'median': float('nan'), 'mad': float('nan'),
                    'robust_mean': float('nan'),
                    'n': 0, 'n_nan': n_nan, 'nan_seeds': nan_seeds,
                    'n_outlier': 0, 'outliers': [],
                }
                continue
            med = float(np.median(varr))
            mad = float(np.median(np.abs(varr - med)))
            if mad <= 0:
                # Constant / degenerate column (n_time, n_per_time, converged=0, ...)
                mask = np.zeros_like(varr, dtype=bool)
            else:
                mask = np.abs(varr - med) > 5.0 * mad
            nb = int(mask.sum())
            stats[key] = {
                'mean': float(varr.mean()),
                'std': float(varr.std()),
                'median': med,
                'mad': mad,
                'robust_mean': float(varr[~mask].mean()) if (~mask).any() else float('nan'),
                'n': int(varr.size),
                'n_nan': n_nan,
                'nan_seeds': nan_seeds,
                'n_outlier': nb,
                'outliers': [int(s) for s in vseeds[mask]],
            }
        return stats

    def save_summary(self, summary: dict, filename: str = None,
                     robust: dict = None):
        """Save the summary statistics to CSV

        Mirrors the legacy result_*.dat layout. When the output of robust_stats() is supplied,
        the median / robust_mean (5xMAD outliers removed) / n_outlier / outliers columns are appended;
        the existing mean/std/n columns stay unchanged (backwards compatible).

        Parameters:
            summary: output of aggregate_results() {key: np.array}
            robust: output of robust_stats() (optional)
        """
        if not summary:
            return

        if filename is None:
            # The file name must contain the family: summaries/ is a globally shared directory, so without the family
            # the same T/nt combination of bernoulli and poisson would write the same file and the later finisher
            # would overwrite the earlier one (this really happened in 2026-09: poisson T200_nt200/nt300 overwrote
            # the bernoulli summaries when they finished).
            filename = (f"{self.family}_{self.method}_T{self.n_time}"
                        f"_nt{self.n_per_time}_summary.csv")

        path = os.path.join(self.summary_dir, filename)

        # Compute mean and standard deviation
        rows = []
        for key, values in summary.items():
            if len(values) > 0:
                arr = np.asarray(values, dtype=float)
                valid = ~np.isnan(arr)
                row = {
                    'metric': key,
                    # NaN (diverged seed) does not enter mean/std, otherwise the whole column collapses to empty;
                    # n/n_valid/n_nan are reported side by side so the exclusion rate stays traceable (state it in the paper).
                    'mean': float(arr[valid].mean()) if valid.any() else float('nan'),
                    'std': float(arr[valid].std()) if valid.any() else float('nan'),
                    'n': len(values),
                    'n_valid': int(valid.sum()),
                    'n_nan': int((~valid).sum()),
                }
                if robust is not None and key in robust:
                    r = robust[key]
                    row['median'] = r['median']
                    row['mad'] = r['mad']
                    row['robust_mean'] = r['robust_mean']
                    row['n_outlier'] = r['n_outlier']
                    row['outliers'] = '; '.join(map(str, r['outliers']))
                    row['nan_seeds'] = '; '.join(map(str, r.get('nan_seeds', [])))
                rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        print(f"  Summary saved to {path}")


    def save_individual_results(self, result: dict):
        """Save the detailed result of one simulation run (used for plotting)"""
        path = os.path.join(
            self.checkpoint_dir,
            f"detail_{self.family}_{self.method}_T{self.n_time}_nt{self.n_per_time}_seed{result['seed']}.npz"
        )

        save_dict = {}
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                save_dict[key] = value
            elif isinstance(value, (float, int)):
                save_dict[key] = np.array([value])

        np.savez_compressed(path, **save_dict)


# ==============================================================================
# Module tests
# ==============================================================================

if __name__ == "__main__":
    import tempfile
    import shutil

    print("=" * 60)
    print("result_manager.py Unit Tests")
    print("=" * 60)

    # Create a temporary directory
    tmpdir = tempfile.mkdtemp()
    try:
        mgr = ResultManager(tmpdir, "bernoulli", "VEM", 200, 600)

        # Test saving
        print("\n1. save_checkpoint():")
        result = {
            'seed': 1,
            'angle_rho': 12.5,
            'TMIAE_mean': 0.034,
            'sigma': 1.05,
            'estimated_params': {'thetamu': np.array([1.0, 2.0, 3.0])},
        }
        mgr.save_checkpoint(1, result)
        assert os.path.exists(mgr._checkpoint_path(1))
        print("   [OK] Checkpoint saved")

        # Test loading
        print("\n2. load_checkpoint():")
        loaded = mgr.load_checkpoint(1)
        print(f"   Loaded: {loaded is not None}")
        assert loaded is not None
        print("   [OK]")

        # Test completed seeds
        print("\n3. get_completed_seeds():")
        seeds = mgr.get_completed_seeds()
        print(f"   Completed seeds: {seeds}")
        assert 1 in seeds
        print("   [OK]")

        # Test aggregation
        print("\n4. aggregate_results():")
        summary = mgr.aggregate_results()
        print(f"   Summary keys: {list(summary.keys())}")
        print("   [OK]")

        # Test saving the summary
        print("\n5. save_summary():")
        mgr.save_summary(summary)
        print("   [OK]")

        print("\n" + "=" * 60)
        print("All tests passed!")
        print("=" * 60)

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
