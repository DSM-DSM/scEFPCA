#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Table S.1 of the Supplementary Materials: the sea ice (J, p, lambda) CV grid.

Regenerates every CSV that documents how J and p were selected for the sea ice
real-data analysis.

Outputs (written to --out-dir, default results_data/seaice/cv):
    cv_grid_20points.csv             one row per (J, p), optimal lambda under
                                     each of the two criteria
    cv_best_per_J_folds_misclass.csv five per-J optima, five folds each
    cv_best_per_J_folds_logloss.csv  the same folds, held-out log-loss
    cv_best_per_J_summary.csv        per-J totals, rates, iterations
    cv_scree_Hj.csv                  two variance criteria side by side for
                                     J = 1..5 at one common setting
                                     (p = 3, lambda = (1,10,1)): the innovation
                                     variances H_j of the AR(p) score process,
                                     and the marginal variances Var(alpha_j) of
                                     the fitted score series (the quantity the
                                     manuscript calls "the empirical variance of
                                     the FPC scores", i.e. the one the 85% rule
                                     is applied to). Cumulative shares of both
                                     are given.
    cv_scree_Hj_optimal.csv          the same columns for J = 1..5 at each
                                     J's own optimal p and lambda
    cv_variance_decomposition.csv    two-way J / p decomposition
    cv_marginal_steps.csv            stepwise J and p effects
    cv_marginal_means.csv            marginal mean per J level (over p) and
                                     per p level (over J), all five J levels
    cv_all_runs.csv                  the complete run table: one row per
                                     (J, p, penalty, fold) tile, 2700 rows, of
                                     which 2698 carry results

Completeness
    2698 of the 2700 tiles landed. The two blanks are
        J=5 p=2 lambda=(10000,10,1) fold 1 (task 40)
        J=5 p=3 lambda=(10000,1,100)  fold 5 (task 74)
    Against a same-penalty-family median of 1.0-1.3 h and a family maximum of
    6.6-7.5 h, both ran past 10 h with zero bytes written to their slice CSV and
    were still running when their 24 h limit expired, so they are recorded as
    non-landing rather than pending. Neither belongs to the optimal penalty
    group of its (J, p) point, so no reported rate, no 1-SE neighbourhood and no
    scree share depends on them.

Penalty parameters are always written as three separate columns
(lambda_s, lambda_t, lambda_pc) so that no field contains a comma.

Inputs:
    --cv-root     one or more roots holding cv_out_J{J}_p{p}/cv_results_slice.csv
                  (and optional cv_out_J{J}_p{p}_m300/ overrides). Roots are read
                  in order; a later root overrides an earlier one per task_id,
                  so pass the rerun root last.
    --scree-root  root holding analyze_J{J}/fit.npz (common setting, J=1..5)
                  and best_J{J}/fit.npz (optimal setting, J=1..5); optional.

Conventions:
    Every position is held out exactly once, so a complete penalty group sums to
    20,210 x 310 = 6,265,100 cell-months.  misclass_rate = sum(n_misclass)/DENOM,
    logloss_rate = sum(n_logloss)/DENOM (half the Bernoulli deviance).
    The per-J optimum is the argmin of misclass_rate; the 1-SE parsimony rule is
    reported in the manuscript text only.
    Two variance criteria are reported side by side in the cv_scree_*.csv files:
      H_j          the innovation variance after the orthogonalisation of
                   Eq.(60), with share_j = H_j / sum_k H_k;
      Var(alpha_j) the marginal variance of the fitted score series, with
                   alpha_share_j = Var(alpha_j) / sum_k Var(alpha_k).
    The second is the quantity the manuscript calls "the empirical variance of
    the FPC scores" and is the one the 85% rule should be applied to. The two
    differ by the AR transfer gain, Var(alpha_j) = H_j * sum_l psi_l^2, so their
    shares differ by a few percentage points (more so at larger J). The basis is
    orthonormal in this fit (G_jk = 0 for j != k), so the cross terms of
    tr(G Sigma) vanish and the Var(alpha_j) shares are an exact decomposition.

Usage:
    python table4_seaice_cv.py --cv-root ROOT_A ROOT_B --scree-root FIT_ROOT
"""

from __future__ import annotations

import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import argparse
import csv
import math
import os
import statistics

try:
    import paths

    _DEFAULT_OUT = str(paths.SEAICE_RESULT / "cv")
except Exception:
    _DEFAULT_OUT = str(HERE.parent.parent / "results_data" / "seaice" / "cv")

N_CELLS = 20210
N_TIME = 310
DENOM = N_CELLS * N_TIME
JS = (1, 2, 3, 4, 5)
PS = (1, 2, 3, 4)
GENERATOR = "code/eval/table4_seaice_cv.py"

# The analyze_J1 .. analyze_J5 fits were run at a single setting so that the H_j
# hierarchy is comparable across J. The fit file does not carry the penalty, so
# that setting is recorded here and repeated in every row of cv_scree_Hj.csv.
COMMON_P = 3
COMMON_LAMBDA = (1.0, 10.0, 1.0)

LAM_HEADER = ["lambda_s", "lambda_t", "lambda_pc"]


def load_point(roots, J, p):
    by = {}
    for root in roots:
        for suffix in ("", "_m300"):
            f = pathlib.Path(root) / ("cv_out_J%d_p%d%s" % (J, p, suffix)) / "cv_results_slice.csv"
            if not f.exists():
                continue
            with f.open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    by[int(row["task_id"])] = row
    if not by:
        raise SystemExit("[FATAL] no CV slice for J=%d p=%d under %s" % (J, p, roots))
    return list(by.values())


def sem(values):
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values) / math.sqrt(len(values))


def groups_of(rows):
    g = {}
    for row in rows:
        key = (float(row["lambmus"]), float(row["lambmut"]), float(row["lambpc"]))
        d = g.setdefault(key, {"mis": 0, "cm": 0, "ll": 0.0, "fm": [], "fl": [], "rows": []})
        d["mis"] += int(row["n_misclass"])
        d["cm"] += int(row["n_cell_months"])
        d["ll"] += float(row["n_logloss"])
        d["fm"].append(int(row["n_misclass"]) / int(row["n_cell_months"]))
        d["fl"].append(float(row["n_logloss"]) / int(row["n_cell_months"]))
        d["rows"].append(row)
    return {k: v for k, v in g.items() if len(v["fm"]) == 5 and v["cm"] == DENOM}


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            if len(r) != len(header):
                raise SystemExit("[FATAL] %s: %d columns, header has %d"
                                 % (path, len(r), len(header)))
            w.writerow(r)


def lam_cells(lam):
    """Render the penalty triple as three CSV cells without trailing zeros."""
    return ["%g" % v for v in lam]


def lam_txt(lam):
    return "(%g, %g, %g)" % lam


def main(argv=None):
    ap = argparse.ArgumentParser(description="Regenerate the sea ice CV tables")
    ap.add_argument("--cv-root", nargs="+", required=True)
    ap.add_argument("--scree-root", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)

    roots = [os.path.abspath(r) for r in args.cv_root]
    out = os.path.abspath(args.out_dir) if args.out_dir else _DEFAULT_OUT
    os.makedirs(out, exist_ok=True)
    written = []

    best_mis = {}
    best_ll = {}
    for J in JS:
        for p in PS:
            g = groups_of(load_point(roots, J, p))
            km = min(g, key=lambda k: g[k]["mis"])
            kl = min(g, key=lambda k: g[k]["ll"])
            best_mis[(J, p)] = (km, g[km])
            best_ll[(J, p)] = (kl, g[kl])

    rows = []
    for J in JS:
        for p in PS:
            lm, gm = best_mis[(J, p)]
            ll, gl = best_ll[(J, p)]
            rows.append([J, p] + lam_cells(lm) + [gm["mis"],
                         "%.10f" % (gm["mis"] / DENOM), "%.10f" % sem(gm["fm"])]
                         + lam_cells(ll) + ["%.6f" % gl["ll"],
                         "%.10f" % (gl["ll"] / DENOM), "%.10f" % sem(gl["fl"])])
    path = os.path.join(out, "cv_grid_20points.csv")
    write_csv(path, ["J", "p"] + ["mis_" + c for c in LAM_HEADER]
              + ["n_misclass", "misclass_rate", "misclass_se"]
              + ["ll_" + c for c in LAM_HEADER]
              + ["n_logloss", "logloss_rate", "logloss_se"], rows)
    written.append(path)

    folds_mis = []
    folds_ll = []
    summary = []
    for J in JS:
        p = min(PS, key=lambda q: best_mis[(J, q)][1]["mis"])
        lam, g = best_mis[(J, p)]
        per_fold = dict((int(r["k_fold"]), r) for r in g["rows"])
        iters = []
        for fold in range(1, 6):
            r = per_fold[fold]
            iters.append(int(r["iter"]))
            n_mis = int(r["n_misclass"])
            n_cm = int(r["n_cell_months"])
            n_ll = float(r["n_logloss"])
            folds_mis.append([J, p] + lam_cells(lam) + [fold, n_mis, n_cm,
                              "%.10f" % (n_mis / n_cm), int(r["diverged"])])
            folds_ll.append([J, p] + lam_cells(lam) + [fold,
                             "%.6f" % n_ll, "%.10f" % (n_ll / n_cm)])
        summary.append([J, p] + lam_cells(lam) + [len(per_fold), g["mis"],
                        "%.10f" % (g["mis"] / DENOM), "%.6f" % g["ll"],
                        "%.10f" % (g["ll"] / DENOM), min(iters), max(iters),
                        "%.1f" % (sum(iters) / len(iters)),
                        sum(int(per_fold[f]["diverged"]) for f in per_fold)])

    for name, header, body in (
            ("cv_best_per_J_folds_misclass.csv",
             ["J", "p"] + LAM_HEADER + ["fold", "n_misclass", "n_cell_months",
                                        "misclass_rate", "diverged"], folds_mis),
            ("cv_best_per_J_folds_logloss.csv",
             ["J", "p"] + LAM_HEADER + ["fold", "n_logloss", "logloss_rate"], folds_ll),
            ("cv_best_per_J_summary.csv",
             ["J", "p"] + LAM_HEADER
             + ["folds_done", "sum_n_misclass", "misclass_rate", "sum_n_logloss",
                "logloss_rate", "iter_min", "iter_max", "iter_mean",
                "divergent_folds"], summary)):
        path = os.path.join(out, name)
        write_csv(path, header, body)
        written.append(path)

    HDR_SCREE = (["J", "p"] + LAM_HEADER + ["iter", "sum_HJ",
                 "H1", "H2", "H3", "H4", "H5",
                 "share1_pct", "share2_pct", "share3_pct", "share4_pct",
                 "share5_pct",
                 "cum1_pct", "cum2_pct", "cum3_pct", "cum4_pct", "cum5_pct",
                 "sum_var_alpha",
                 "var_alpha1", "var_alpha2", "var_alpha3", "var_alpha4",
                 "var_alpha5",
                 "alpha_share1_pct", "alpha_share2_pct", "alpha_share3_pct",
                 "alpha_share4_pct", "alpha_share5_pct",
                 "alpha_cum1_pct", "alpha_cum2_pct", "alpha_cum3_pct",
                 "alpha_cum4_pct", "alpha_cum5_pct"])

    if args.scree_root:
        try:
            import numpy as np
        except Exception:
            np = None

        def scree_block(entries):
            """entries is a list of (J, p, lambda, sub-directory).

            两套方差准则并列输出，便于核对口径：
              H_j           —— AR(p) 得分过程的创新方差（模型参数）。
              Var(alpha_j)  —— 拟合得到的得分序列的边际（样本）方差，即论文
                               4.3 节所说的 "empirical variance of the FPC
                               scores"，85% 规则应当读这一组。
            两者相差 AR 传递函数的增益平方和：Var(alpha_j) = H_j * sum_l psi_l^2。
            由于增益逐 j 不同，两套份额会相差几个百分点（J 越大差得越多）。
            """
            table = []
            if np is None:
                return table
            for J, p, lam, sub in entries:
                f = pathlib.Path(args.scree_root) / sub / "fit.npz"
                if not f.exists():
                    print("[note] missing %s, J=%d skipped" % (f, J))
                    continue
                with np.load(f) as z:
                    HJ = z["HJ"].astype(float)
                    hj = np.diag(HJ) if HJ.ndim == 2 else HJ
                    it = int(z["iter"])
                    al = (z["alphahat"].astype(float).ravel()
                          if "alphahat" in z else None)
                nj = len(hj)
                # ---- 准则一：H_j（创新方差） ----
                total = float(hj.sum())
                hcell = ["%.1f" % float(x) for x in hj]
                share = [100.0 * float(x) / total for x in hj]
                scell = ["%.4f" % v for v in share]
                acc = 0.0
                ccell = []
                for v in share:
                    acc += v
                    ccell.append("%.4f" % acc)
                # ---- 准则二：Var(alpha_j)（得分序列的边际方差） ----
                # alphahat 按时间点堆叠，长度 T*J -> reshape(T, J) 后按列取方差
                if al is None or al.size % nj:
                    vatot = ""
                    vcell = [""] * nj
                    vacell = [""] * nj
                    vaccell = [""] * nj
                else:
                    T = al.size // nj
                    A = al.reshape(T, nj)
                    va = A.var(axis=0, ddof=1)
                    tot_va = float(va.sum())
                    vatot = "%.1f" % tot_va
                    vcell = ["%.1f" % float(x) for x in va]
                    vsh = [100.0 * float(x) / tot_va for x in va]
                    vacell = ["%.4f" % v for v in vsh]
                    acc = 0.0
                    vaccell = []
                    for v in vsh:
                        acc += v
                        vaccell.append("%.4f" % acc)
                # 补齐到五列（J < 5 时）
                pad = 5 - nj
                for cells in (hcell, scell, ccell, vcell, vacell, vaccell):
                    cells += [""] * pad
                table.append([J, p] + lam_cells(lam) + [it, "%.1f" % total]
                             + hcell + scell + ccell
                             + [vatot] + vcell + vacell + vaccell)
            return table

        common = scree_block([(J, COMMON_P, COMMON_LAMBDA, "analyze_J%d" % J)
                              for J in JS])
        if common:
            path = os.path.join(out, "cv_scree_Hj.csv")
            write_csv(path, HDR_SCREE, common)
            written.append(path)
            # 同时打印 Var(alpha_j) 口径的份额与累积，便于直接核对 85% 规则
            i_sh = HDR_SCREE.index("alpha_share1_pct")
            i_cu = HDR_SCREE.index("alpha_cum1_pct")
            print("scree (common p=%d, lambda=%s): Var(alpha_j) share / cumulative"
                  % (COMMON_P, lam_txt(COMMON_LAMBDA)))
            for row in common:
                sh = [c for c in row[i_sh:i_sh + 5] if c]
                cu = [c for c in row[i_cu:i_cu + 5] if c]
                print("  J=%d shares=%s cum=%s" % (row[0], sh, cu))

        optimal = []
        for J in JS:
            p = min(PS, key=lambda q: best_mis[(J, q)][1]["mis"])
            optimal.append((J, p, best_mis[(J, p)][0], "best_J%d" % J))
        opt = scree_block(optimal)
        if opt:
            path = os.path.join(out, "cv_scree_Hj_optimal.csv")
            write_csv(path, HDR_SCREE, opt)
            written.append(path)
    else:
        print("[note] --scree-root not given: cv_scree_Hj.csv skipped")

    vals = [best_mis[(J, p)][1]["mis"] for J in JS for p in PS]
    grand = sum(vals) / len(vals)
    ss_j = sum(len(PS) * ((sum(best_mis[(J, p)][1]["mis"] for p in PS) / len(PS) - grand) ** 2)
               for J in JS)
    ss_p = sum(len(JS) * ((sum(best_mis[(J, p)][1]["mis"] for J in JS) / len(JS) - grand) ** 2)
               for p in PS)
    ss_tot = sum((v - grand) ** 2 for v in vals)
    ss_res = ss_tot - ss_j - ss_p
    path = os.path.join(out, "cv_variance_decomposition.csv")
    write_csv(path, ["component", "sum_sq", "df", "mean_sq", "share_pct"],
              [["J_main_effect", "%.4f" % ss_j, 4, "%.4f" % (ss_j / 4),
                "%.6f" % (100 * ss_j / ss_tot)],
               ["p_main_effect", "%.4f" % ss_p, 3, "%.4f" % (ss_p / 3),
                "%.6f" % (100 * ss_p / ss_tot)],
               ["residual_JxP", "%.4f" % ss_res, 12, "%.4f" % (ss_res / 12),
                "%.6f" % (100 * ss_res / ss_tot)],
               ["total", "%.4f" % ss_tot, 19, "", "100.000000"]])
    written.append(path)

    steps = []
    for p in PS:
        for a, b in zip(JS[:-1], JS[1:]):
            steps.append(["J", "p=%d" % p, a, b,
                          best_mis[(a, p)][1]["mis"] - best_mis[(b, p)][1]["mis"]])
    for J in JS:
        for a, b in zip(PS[:-1], PS[1:]):
            steps.append(["p", "J=%d" % J, a, b,
                          best_mis[(J, a)][1]["mis"] - best_mis[(J, b)][1]["mis"]])
    path = os.path.join(out, "cv_marginal_steps.csv")
    write_csv(path, ["axis", "fixed_level", "from_level", "to_level",
                     "delta_n_misclass"], steps)
    written.append(path)

    means = []
    for J in JS:
        cell = [best_mis[(J, p)][1]["mis"] for p in PS]
        means.append(["J", J, len(cell), "%.1f" % (sum(cell) / len(cell)),
                      "%.10f" % (sum(cell) / len(cell) / DENOM),
                      min(cell), max(cell)])
    for p in PS:
        cell = [best_mis[(J, p)][1]["mis"] for J in JS]
        means.append(["p", p, len(cell), "%.1f" % (sum(cell) / len(cell)),
                      "%.10f" % (sum(cell) / len(cell) / DENOM),
                      min(cell), max(cell)])
    path = os.path.join(out, "cv_marginal_means.csv")
    write_csv(path, ["axis", "level", "n_points", "mean_n_misclass",
                     "mean_misclass_rate", "min_n_misclass", "max_n_misclass"],
              means)
    written.append(path)

    # ---------------- pass 5: the complete run table ----------------
    all_rows = {}
    triples = set()
    for J in JS:
        for p in PS:
            for root in roots:
                for suffix in ("", "_m300"):
                    f = pathlib.Path(root) / ("cv_out_J%d_p%d%s" % (J, p, suffix)) / "cv_results_slice.csv"
                    if not f.exists():
                        continue
                    with f.open(newline="", encoding="utf-8") as fh:
                        for row in csv.DictReader(fh):
                            key = (J, p, float(row["lambmus"]), float(row["lambmut"]),
                                   float(row["lambpc"]), int(row["k_fold"]))
                            all_rows[key] = row
                            triples.add(key[2:5])
    grid = sorted(triples, key=lambda t: (t[0], t[1], t[2]))
    if len(grid) != 27:
        raise SystemExit("[FATAL] expected 27 penalty triples, found %d" % len(grid))

    runs = []
    missing = []
    for J in JS:
        for p in PS:
            for lam in grid:
                for fold in range(1, 6):
                    key = (J, p) + lam + (fold,)
                    hit = all_rows.get(key)
                    if hit is None:
                        missing.append("%d/%d/%.10g,%.10g,%.10g/f%d" % ((J, p) + lam + (fold,)))
                        runs.append([J, p, "%g" % lam[0], "%g" % lam[1], "%g" % lam[2],
                                     fold, "", "", "", "", "", "", "", "", "", "", ""])
                        continue
                    row = hit
                    n_mis = int(row["n_misclass"])
                    n_cm = int(row["n_cell_months"])
                    n_ll = float(row["n_logloss"])
                    runs.append([J, p, "%g" % lam[0], "%g" % lam[1], "%g" % lam[2], fold,
                                 int(row["task_id"]), int(row["n_train"]),
                                 int(row["n_test"]), n_cm, n_mis,
                                 "%.10f" % (n_mis / n_cm), "%.6f" % n_ll,
                                 "%.10f" % (n_ll / n_cm), int(row["iter"]),
                                 int(row["diverged"]),
                                 "%.1f" % float(row.get("wall_s") or 0.0)])
    path = os.path.join(out, "cv_all_runs.csv")
    write_csv(path, ["J", "p", "lambda_s", "lambda_t", "lambda_pc", "fold",
                     "task_id", "n_train", "n_test", "n_cell_months", "n_misclass",
                     "misclass_rate", "n_logloss", "logloss_rate", "iter",
                     "diverged", "wall_s"], runs)
    written.append(path)

    print("generator=%s" % GENERATOR)
    for J in JS:
        p = min(PS, key=lambda q: best_mis[(J, q)][1]["mis"])
        g = best_mis[(J, p)][1]
        print("  J=%d p=%d lambda=%s n_misclass=%d rate=%.8f"
              % (J, p, lam_txt(best_mis[(J, p)][0]), g["mis"], g["mis"] / DENOM))
    print("variance share: J=%.4f%% p=%.4f%% resid=%.4f%%"
          % (100 * ss_j / ss_tot, 100 * ss_p / ss_tot, 100 * ss_res / ss_tot))
    for w in written:
        print("wrote=%s" % os.path.basename(w))
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
