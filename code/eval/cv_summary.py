#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CV summary of the sea-ice analysis: the penalty selection behind the reported model.

The Supplementary Materials (Section F.1) and the main text (Section 4.3) describe the
tuning of the sea-ice model as follows: the penalty parameters are chosen from the
27-point grid, the single fit at (Jmax, pmax) = (4, 4) supplies the scree plot of
Supplementary Figure S.7, and at J = 2 the cross validation selects p = 2 and the
penalty.  This script rebuilds the three summary tables behind that description from
the raw five-fold leave-location-out CV slices shipped in results_data/seaice/cv/:
it needs no external input and no network access.

Inputs (directory results_data/seaice/cv/)
    raw/cv_slice_J<J>_p<p>.csv
        one row per (penalty triple, fold) tile of the five (J, p) points narrated in
        the manuscript: (2,1) (2,2) (2,3) (2,4) (4,4).  Each file holds 27 penalty
        triples x 5 folds = 135 tiles.
    cv_scree_p4.csv
        one row: the marginal variances Var(alpha_j) of the fit with Jmax = 4 and
        pmax = 4, at the penalty selected for that (J, p = 4) point, together with
        the shares and the cumulative shares.  The fit file is not shipped (about
        50 MB), so this summary is the shipped input of Supplementary Figure S.7.

Outputs
    cv_selected_points.csv           the optimal penalty of each of the five points
                                     under both criteria, with the raw counts, the
                                     rates, the fold standard error and the
                                     iteration statistics
    cv_selected_folds_misclass.csv   the five folds of every optimum, 25 rows
    cv_selected_folds_logloss.csv    the same 25 folds, held-out Bernoulli log-loss

Conventions
    Every spatial cell is held out exactly once, so a complete penalty group sums to
    20,210 x 310 = 6,265,100 cell-months and one fold contributes 4,042 x 310 =
    1,253,020.  misclass_rate = sum(n_misclass) / 6,265,100 and logloss_rate =
    sum(n_logloss) / 6,265,100, i.e. half the Bernoulli deviance per cell-month.  The
    penalty of a point is the argmin of the misclassification rate; the log-loss is
    reported as a companion criterion, and the two select the same triple at every
    one of the five points.  The penalty behind cv_scree_p4.csv is the (J, p = 4)
    optimum, which is asserted against the values carried by that file.

Usage
    python code/eval/cv_summary.py
    python code/eval/cv_summary.py --out-dir SCRATCH

    (run from the repository root, as in the README)
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

try:
    import paths

    _CV_DIR = paths.SEAICE_RESULT / "cv"
except Exception:                                   # pragma: no cover
    _CV_DIR = HERE.parent.parent / "results_data" / "seaice" / "cv"

N_CELLS = 20210
N_TIME = 310
N_TRAIN = 16168
N_TEST = 4042
N_FOLDS = 5
DENOM = N_CELLS * N_TIME                            # 6,265,100 cell-months

# The five (J, p) points behind the manuscript: the p axis at J = 2 and the
# (Jmax, pmax) = (4, 4) fit that supplies the scree plot.
POINTS = ((2, 1), (2, 2), (2, 3), (2, 4), (4, 4))
SCREE_J = 4
SCREE_P = 4

GRID_MUS = (1.0, 100.0, 10000.0)
GRID_MUT = (0.1, 1.0, 10.0)
GRID_PC = (1.0, 100.0, 10000.0)

LAM_HEADER = ["lambda_s", "lambda_t", "lambda_pc"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            if len(row) != len(header):
                raise SystemExit("[FATAL] %s: %d columns, header has %d"
                                 % (path, len(row), len(header)))
            writer.writerow(row)


def lam_cells(lam):
    return ["%g" % v for v in lam]


def lam_txt(lam):
    return "(%g, %g, %g)" % lam


def sem(values):
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values) / math.sqrt(len(values))


def load_point(cv_dir, J, p):
    path = pathlib.Path(cv_dir) / "raw" / ("cv_slice_J%d_p%d.csv" % (J, p))
    if not path.is_file():
        raise SystemExit("[FATAL] missing raw CV slice %s" % path)
    rows = read_csv(path)
    if len(rows) != len(GRID_MUS) * len(GRID_MUT) * len(GRID_PC) * N_FOLDS:
        raise SystemExit("[FATAL] %s: %d tiles, expected 135" % (path, len(rows)))
    for row in rows:
        if int(row["J"]) != J or int(row["p"]) != p:
            raise SystemExit("[FATAL] %s: a row is labelled J=%s p=%s"
                             % (path, row["J"], row["p"]))
        if int(row["n_test"]) != N_TEST or int(row["n_train"]) != N_TRAIN:
            raise SystemExit("[FATAL] %s: unexpected fold geometry" % path)
    return rows


def group_by_penalty(rows):
    groups = {}
    for row in rows:
        key = (float(row["lambmus"]), float(row["lambmut"]), float(row["lambpc"]))
        groups.setdefault(key, []).append(row)
    grid = sorted(groups)
    expected = sorted((a, b, c) for a in GRID_MUS for b in GRID_MUT for c in GRID_PC)
    if grid != expected:
        raise SystemExit("[FATAL] the penalty grid is not the documented 3 x 3 x 3 one")
    out = {}
    for key, rows_k in groups.items():
        rows_k = sorted(rows_k, key=lambda r: int(r["k_fold"]))
        if [int(r["k_fold"]) for r in rows_k] != list(range(1, N_FOLDS + 1)):
            raise SystemExit("[FATAL] penalty %s does not carry folds 1..5" % (key,))
        cell_months = sum(int(r["n_cell_months"]) for r in rows_k)
        if cell_months != DENOM:
            raise SystemExit("[FATAL] penalty %s sums to %d cell-months, expected %d"
                             % (key, cell_months, DENOM))
        out[key] = {
            "rows": rows_k,
            "mis": sum(int(r["n_misclass"]) for r in rows_k),
            "ll": sum(float(r["n_logloss"]) for r in rows_k),
            "fold_mis": [int(r["n_misclass"]) / int(r["n_cell_months"]) for r in rows_k],
            "fold_ll": [float(r["n_logloss"]) / int(r["n_cell_months"]) for r in rows_k],
        }
    return out


def optima(groups):
    """Argmin of each criterion, with a deterministic tie-break on the penalty triple."""
    best_mis = min(sorted(groups), key=lambda k: (groups[k]["mis"], k))
    best_ll = min(sorted(groups), key=lambda k: (groups[k]["ll"], k))
    return best_mis, best_ll


def iterate_stats(groups, lam):
    rows = groups[lam]["rows"]
    iters = [int(r["iter"]) for r in rows]
    return min(iters), max(iters), sum(iters) / len(iters), sum(int(r["diverged"]) for r in rows)


def build_points(cv_dir):
    """Return {(J, p): dict(best_mis, best_ll, groups)} for the five narrated points."""
    out = {}
    for J, p in POINTS:
        groups = group_by_penalty(load_point(cv_dir, J, p))
        best_mis, best_ll = optima(groups)
        if best_mis != best_ll:
            print("[warn] J=%d p=%d: the two criteria disagree, %s vs %s"
                  % (J, p, lam_txt(best_mis), lam_txt(best_ll)))
        out[(J, p)] = {"best_mis": best_mis, "best_ll": best_ll, "groups": groups}
    return out


def load_scree(cv_dir):
    path = pathlib.Path(cv_dir) / "cv_scree_p4.csv"
    if not path.is_file():
        raise SystemExit("[FATAL] missing %s" % path)
    rows = read_csv(path)
    out = {}
    for row in rows:
        J = int(row["J"])
        if int(row["p"]) != SCREE_P:
            raise SystemExit("[FATAL] %s carries p=%s, expected p=%d" % (path, row["p"], SCREE_P))
        cum = [float(row["alpha_cum%d_pct" % j]) for j in range(1, J + 1)]
        if cum[-1] < 100.0 - 1e-6 or cum[-1] > 100.0 + 1e-6:
            raise SystemExit("[FATAL] %s: the J=%d cumulative share ends at %.6f" % (path, J, cum[-1]))
        out[J] = {"iter": int(row["iter"]),
                  "lambda": (float(row["lambda_s"]), float(row["lambda_t"]),
                             float(row["lambda_pc"])),
                  "var": [float(row["var_alpha%d" % j]) for j in range(1, J + 1)],
                  "share": [float(row["alpha_share%d_pct" % j]) for j in range(1, J + 1)],
                  "cum": cum}
    if sorted(out) != [SCREE_J]:
        raise SystemExit("[FATAL] %s carries J=%s, expected [%d]"
                         % (path, sorted(out), SCREE_J))
    return out


def check_scree_against_cv(scree, points):
    """The penalty of the p = 4 scree fit must be the (J, p = 4) CV optimum."""
    lam = points[(SCREE_J, SCREE_P)]["best_mis"]
    if tuple(round(v, 10) for v in scree[SCREE_J]["lambda"]) != tuple(round(v, 10) for v in lam):
        raise SystemExit("[FATAL] the J=%d p=4 scree fit uses the penalty %s but the CV "
                         "optimum is %s" % (SCREE_J, lam_txt(scree[SCREE_J]["lambda"]), lam_txt(lam)))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Rebuild the sea-ice CV summary CSVs from the shipped CV data")
    ap.add_argument("--cv-dir", default=None,
                    help="directory holding raw/ and cv_scree_p4.csv (default: results_data/seaice/cv)")
    ap.add_argument("--out-dir", default=None,
                    help="directory receiving the three CSVs (default: the --cv-dir directory)")
    args = ap.parse_args(argv)

    cv_dir = pathlib.Path(args.cv_dir) if args.cv_dir else pathlib.Path(_CV_DIR)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else cv_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    points = build_points(cv_dir)
    scree = load_scree(cv_dir)
    check_scree_against_cv(scree, points)

    # ---- the five-point summary ----
    point_rows = []
    for J, p in POINTS:
        entry = points[(J, p)]
        lam = entry["best_mis"]
        group = entry["groups"][lam]
        lam_ll = entry["best_ll"]
        group_ll = entry["groups"][lam_ll]
        it_min, it_max, it_mean, n_div = iterate_stats(entry["groups"], lam)
        point_rows.append([J, p] + lam_cells(lam)
                           + [group["mis"], "%.10f" % (group["mis"] / DENOM),
                              "%.10f" % sem(group["fold_mis"]), N_FOLDS]
                           + lam_cells(lam_ll)
                           + ["%.6f" % group_ll["ll"], "%.10f" % (group_ll["ll"] / DENOM),
                              "%.10f" % sem(group_ll["fold_ll"])]
                           + [it_min, it_max, "%.1f" % it_mean, n_div])
    path_points = out_dir / "cv_selected_points.csv"
    write_csv(path_points,
              ["J", "p"] + ["mis_" + c for c in LAM_HEADER]
              + ["n_misclass", "misclass_rate", "misclass_se", "folds_done"]
              + ["ll_" + c for c in LAM_HEADER]
              + ["n_logloss", "logloss_rate", "logloss_se"]
              + ["iter_min", "iter_max", "iter_mean", "divergent_folds"],
              point_rows)

    # ---- the fold-level tables ----
    folds_mis = []
    folds_ll = []
    for J, p in POINTS:
        entry = points[(J, p)]
        lam = entry["best_mis"]
        for row in entry["groups"][lam]["rows"]:
            fold = int(row["k_fold"])
            n_mis = int(row["n_misclass"])
            n_cm = int(row["n_cell_months"])
            n_ll = float(row["n_logloss"])
            folds_mis.append([J, p] + lam_cells(lam)
                             + [fold, int(row["n_train"]), int(row["n_test"]), n_cm,
                                n_mis, "%.10f" % (n_mis / n_cm), int(row["iter"]),
                                int(row["diverged"]), int(row["task_id"])])
            folds_ll.append([J, p] + lam_cells(lam) + [fold, "%.6f" % n_ll,
                                                       "%.10f" % (n_ll / n_cm)])
    path_fmis = out_dir / "cv_selected_folds_misclass.csv"
    write_csv(path_fmis,
              ["J", "p"] + LAM_HEADER
              + ["fold", "n_train", "n_test", "n_cell_months", "n_misclass",
                 "misclass_rate", "iter", "diverged", "task_id"],
              folds_mis)
    path_fll = out_dir / "cv_selected_folds_logloss.csv"
    write_csv(path_fll,
              ["J", "p"] + LAM_HEADER + ["fold", "n_logloss", "logloss_rate"],
              folds_ll)

    # ---- report, and assert the selected model described in the manuscript ----
    print("generator=code/eval/cv_summary.py")
    print("cv dir=%s" % cv_dir)
    for J, p in POINTS:
        entry = points[(J, p)]
        lam = entry["best_mis"]
        group = entry["groups"][lam]
        print("  J=%d p=%d lambda=%s n_misclass=%d rate=%.10f n_logloss=%.3f folds=%d"
              % (J, p, lam_txt(lam), group["mis"], group["mis"] / DENOM,
                 group["ll"], len(group["rows"])))
    print("scree (p=%d):" % SCREE_P)
    for J in [SCREE_J]:
        print("  J=%d lambda=%s iter=%d shares=%s cumulative=%s"
              % (J, lam_txt(scree[J]["lambda"]), scree[J]["iter"],
                 ["%.2f" % v for v in scree[J]["share"]],
                 ["%.2f" % v for v in scree[J]["cum"]]))

    ps = [p for (J, p) in POINTS if J == 2]
    best_p = min(ps, key=lambda p: points[(2, p)]["groups"][points[(2, p)]["best_mis"]]["mis"])
    if best_p != 2:
        raise SystemExit("[FATAL] the CV optimum at J=2 is p=%d, expected p=2" % best_p)
    if lam_txt(points[(2, 2)]["best_mis"]) != "(1, 10, 10000)":
        raise SystemExit("[FATAL] the selected penalty at (2,2) is %s, expected (1, 10, 10000)"
                         % lam_txt(points[(2, 2)]["best_mis"]))
    if lam_txt(scree[SCREE_J]["lambda"]) != "(1, 10, 10000)":
        raise SystemExit("[FATAL] the (J,p)=(4,4) penalty is %s, expected (1, 10, 10000)"
                         % lam_txt(scree[SCREE_J]["lambda"]))
    print("selected: J=2, p=2, lambda=(1, 10, 10000)")

    for path in (path_points, path_fmis, path_fll):
        print("wrote=%s" % path)
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
