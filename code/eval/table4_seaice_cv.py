#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Supplementary Tables S.1 and S.2 of the sea-ice analysis: how J, p and the penalty were selected.

Section F of the Supplementary Materials reports two tables behind the tuning of the
sea-ice model:

    Table S.1 (label tab:scree)  the cumulative empirical variance shares of the fits
                                 with J = 2, 3, 4, 5 at p = 4
    Table S.2 (label tab:cv_p)   the leave-location-out misclassification counts and
                                 rates at J = 2 for p = 1, ..., 4

This script rebuilds both tables, and the summary tables behind them, from the data
shipped in results_data/seaice/cv/.  It needs no external input and no network access.

Inputs (directory results_data/seaice/cv/)
    raw/cv_slice_J<J>_p<p>.csv
        one row per (penalty triple, fold) tile of the seven (J, p) points narrated
        in the paper: (2,1) (2,2) (2,3) (2,4) (3,4) (4,4) (5,4).  Each file holds
        27 penalty triples x 5 folds = 135 tiles.
    cv_scree_p4.csv
        the marginal variances Var(alpha_j) of the four fits with J = 2, 3, 4, 5 at
        p = 4, each at the penalty selected for that (J, p = 4) point, together with
        the shares and the cumulative shares.  The four fit files are not shipped,
        so this summary is the shipped input of Table S.1 and of Supplementary
        Figure S.7.

Outputs
    cv_selected_points.csv           the optimal penalty of each of the seven points
                                     under both criteria, with the raw counts, the
                                     rates, the fold standard error and the
                                     iteration statistics
    cv_selected_folds_misclass.csv   the five folds of every optimum, 35 rows
    cv_selected_folds_logloss.csv    the same 35 folds, held-out Bernoulli log-loss
    tableS1_scree.tex                the Table S.1 float
    tableS2_cv_p.tex                 the Table S.2 float

Conventions
    Every spatial cell is held out exactly once, so a complete penalty group sums to
    20,210 x 310 = 6,265,100 cell-months and one fold contributes 4,042 x 310 =
    1,253,020.  misclass_rate = sum(n_misclass) / 6,265,100 and logloss_rate =
    sum(n_logloss) / 6,265,100, i.e. half the Bernoulli deviance per cell-month.  The
    penalty of a point is the argmin of the misclassification rate; the log-loss is
    reported as a companion criterion, and the two select the same triple at every
    one of the seven points.  The penalty behind Table S.1 is the (J, p = 4) optimum,
    which is asserted against the values carried by cv_scree_p4.csv.

Usage
    python code/eval/table4_seaice_cv.py
    python code/eval/table4_seaice_cv.py --paper-tex ../paper_dist/supplementary.tex
    python code/eval/table4_seaice_cv.py --out-dir SCRATCH --tex-out SCRATCH

    (run from the repository root, as in the README)
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

try:
    import paths

    _CV_DIR = paths.SEAICE_RESULT / "cv"
    _TEX_OUT = paths.TAB_OUT
except Exception:                                   # pragma: no cover
    _CV_DIR = HERE.parent.parent / "results_data" / "seaice" / "cv"
    _TEX_OUT = HERE.parent.parent / "output" / "tables"

N_CELLS = 20210
N_TIME = 310
N_TRAIN = 16168
N_TEST = 4042
N_FOLDS = 5
DENOM = N_CELLS * N_TIME                            # 6,265,100 cell-months

# The seven (J, p) points narrated in the main text and in Section F: the J axis is
# compared at p = 4 and the p axis at J = 2; (2, 2) is the point at which the penalty
# itself is selected.
POINTS = ((2, 1), (2, 2), (2, 3), (2, 4), (3, 4), (4, 4), (5, 4))
SCREE_JS = (2, 3, 4, 5)
SCREE_P = 4

GRID_MUS = (1.0, 100.0, 10000.0)
GRID_MUT = (0.1, 1.0, 10.0)
GRID_PC = (1.0, 100.0, 10000.0)

LAM_HEADER = ["lambda_s", "lambda_t", "lambda_pc"]

CAPTION_S1 = ("The cumulative empirical variance of the fitted FPC scores, in percent, "
              "for the fits with $J=2,3,4,5$ at $p=4$.")
CAPTION_S2 = ("The leave-location-out misclassification counts and rates for the AR order "
              "$p$ with $J=2$.")


# --------------------------------------------------------------------------------------
# input helpers
# --------------------------------------------------------------------------------------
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


def write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def lam_cells(lam):
    return ["%g" % v for v in lam]


def lam_txt(lam):
    return "(%g, %g, %g)" % lam


def sem(values):
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values) / math.sqrt(len(values))


def tex_int(n):
    return format(int(n), ",").replace(",", "{,}")


# --------------------------------------------------------------------------------------
# the seven CV points
# --------------------------------------------------------------------------------------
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
    """Return {(J, p): dict(best_mis, best_ll, group)} for the seven narrated points."""
    out = {}
    for J, p in POINTS:
        groups = group_by_penalty(load_point(cv_dir, J, p))
        best_mis, best_ll = optima(groups)
        if best_mis != best_ll:
            print("[warn] J=%d p=%d: the two criteria disagree, %s vs %s"
                  % (J, p, lam_txt(best_mis), lam_txt(best_ll)))
        out[(J, p)] = {"best_mis": best_mis, "best_ll": best_ll, "groups": groups}
    return out


# --------------------------------------------------------------------------------------
# the scree input of Table S.1
# --------------------------------------------------------------------------------------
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
    if sorted(out) != list(SCREE_JS):
        raise SystemExit("[FATAL] %s carries J=%s, expected %s"
                         % (path, sorted(out), list(SCREE_JS)))
    return out


def check_scree_against_cv(scree, points):
    """The penalty of each p = 4 scree fit must be the (J, p = 4) CV optimum."""
    for J in SCREE_JS:
        lam = points[(J, SCREE_P)]["best_mis"]
        if tuple(round(v, 10) for v in scree[J]["lambda"]) != tuple(round(v, 10) for v in lam):
            raise SystemExit("[FATAL] the J=%d p=4 scree fit uses the penalty %s but the CV "
                             "optimum is %s" % (J, lam_txt(scree[J]["lambda"]), lam_txt(lam)))


# --------------------------------------------------------------------------------------
# the two LaTeX tables
# --------------------------------------------------------------------------------------
def build_table_s1(scree):
    lines = []
    lines.append(r"\begin{table}[!h]")
    lines.append(r"    \centering")
    lines.append(r"    \caption{%s}" % CAPTION_S1)
    lines.append(r"    \label{tab:scree}")
    lines.append(r"    \vspace{6pt}")
    lines.append(r"    \setlength{\tabcolsep}{6pt}")
    lines.append(r"    \begin{tabular}{cccccc}")
    lines.append(r"        \hline")
    lines.append(r"        $J$ & FPC1(\%) & FPC2(\%) & FPC3(\%) & FPC4(\%) & FPC5(\%) \\")
    lines.append(r"        \hline")
    for J in SCREE_JS:
        cells = ["%.2f" % v for v in scree[J]["cum"]] + ["-"] * (5 - J)
        lines.append(r"        %d & %s \\" % (J, " & ".join(cells)))
    lines.append(r"        \hline")
    lines.append(r"    \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def build_table_s2(points):
    ps = [p for (J, p) in POINTS if J == 2]
    ps.sort()
    counts = ["%s" % tex_int(points[(2, p)]["groups"][points[(2, p)]["best_mis"]]["mis"]) for p in ps]
    rates = ["%.5f" % (points[(2, p)]["groups"][points[(2, p)]["best_mis"]]["mis"] / DENOM)
             for p in ps]
    lines = []
    lines.append(r"\begin{table}[!h]")
    lines.append(r"    \centering")
    lines.append(r"    \caption{%s}" % CAPTION_S2)
    lines.append(r"    \label{tab:cv_p}")
    lines.append(r"    \vspace{6pt}")
    lines.append(r"    \begin{tabular}{lcccc}")
    lines.append(r"        \hline")
    lines.append(r"        & %s \\" % " & ".join("$p=%d$" % p for p in ps))
    lines.append(r"        \hline")
    lines.append(r"        $n_{\text{misclass}}$ & %s \\" % " & ".join(counts))
    lines.append(r"        MCR & %s \\" % " & ".join(rates))
    lines.append(r"        \hline")
    lines.append(r"    \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# comparison against the manuscript
# --------------------------------------------------------------------------------------
def table_block(tex, label):
    anchor = tex.find("\\label{%s}" % label)
    if anchor < 0:
        return None
    start = tex.rfind("\\begin{table}", 0, anchor)
    if start < 0:
        return None
    end = tex.find("\\end{table}", anchor)
    if end < 0:
        return None
    return tex[start:end + len("\\end{table}")]


def normalise(tex):
    """Drop LaTeX comments (an escaped percent sign is not a comment) and collapse spaces."""
    body = []
    for line in tex.splitlines():
        cut = len(line)
        for i, ch in enumerate(line):
            if ch == "%" and (i == 0 or line[i - 1] != "\\"):
                cut = i
                break
        body.append(line[:cut])
    return re.sub(r"\s+", " ", " ".join(body)).strip()


def compare(label, produced, paper_tex_path):
    tex = pathlib.Path(paper_tex_path).read_text(encoding="utf-8")
    block = table_block(tex, label)
    if block is None:
        print("CHECK %s=SKIP (no \\label{%s} in %s)" % (label, label, paper_tex_path))
        return True
    mine = normalise(produced)
    theirs = normalise(block)
    if mine == theirs:
        print("CHECK %s=PASS" % label)
        return True
    i = 0
    while i < min(len(mine), len(theirs)) and mine[i] == theirs[i]:
        i += 1
    print("CHECK %s=FAIL" % label)
    print("  first difference at character %d" % i)
    print("  produced : ...%s..." % mine[max(0, i - 60): i + 120].replace("\n", " "))
    print("  manuscript: ...%s..." % theirs[max(0, i - 60): i + 120].replace("\n", " "))
    return False


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Rebuild Supplementary Tables S.1 and S.2 from the shipped CV data")
    ap.add_argument("--cv-dir", default=None,
                    help="directory holding raw/ and cv_scree_p4.csv (default: results_data/seaice/cv)")
    ap.add_argument("--out-dir", default=None,
                    help="directory receiving the three CSVs (default: the --cv-dir directory)")
    ap.add_argument("--tex-out", default=None,
                    help="directory receiving the two .tex files (default: output/tables)")
    ap.add_argument("--paper-tex", default=None,
                    help="supplementary.tex to compare the two tables against; the check is "
                         "fatal when this option is given explicitly")
    args = ap.parse_args(argv)

    cv_dir = pathlib.Path(args.cv_dir) if args.cv_dir else pathlib.Path(_CV_DIR)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else cv_dir
    tex_out = pathlib.Path(args.tex_out) if args.tex_out else pathlib.Path(_TEX_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_out.mkdir(parents=True, exist_ok=True)

    points = build_points(cv_dir)
    scree = load_scree(cv_dir)
    check_scree_against_cv(scree, points)

    # ---- the seven-point summary ----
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

    # ---- the two manuscript tables ----
    tex_s1 = build_table_s1(scree)
    tex_s2 = build_table_s2(points)
    path_s1 = tex_out / "tableS1_scree.tex"
    path_s2 = tex_out / "tableS2_cv_p.tex"
    write_text(path_s1, tex_s1)
    write_text(path_s2, tex_s2)

    # ---- report ----
    print("generator=code/eval/table4_seaice_cv.py")
    print("cv dir=%s" % cv_dir)
    for J, p in POINTS:
        entry = points[(J, p)]
        lam = entry["best_mis"]
        group = entry["groups"][lam]
        print("  J=%d p=%d lambda=%s n_misclass=%d rate=%.10f n_logloss=%.3f folds=%d"
              % (J, p, lam_txt(lam), group["mis"], group["mis"] / DENOM,
                 group["ll"], len(group["rows"])))
    print("scree (p=%d):" % SCREE_P)
    for J in SCREE_JS:
        print("  J=%d lambda=%s iter=%d cumulative=%s"
              % (J, lam_txt(scree[J]["lambda"]), scree[J]["iter"],
                 ["%.2f" % v for v in scree[J]["cum"]]))
    for path in (path_points, path_fmis, path_fll, path_s1, path_s2):
        print("wrote=%s" % path)

    # ---- compare against the manuscript when it is reachable ----
    paper_tex = None
    fatal = False
    if args.paper_tex:
        paper_tex = pathlib.Path(args.paper_tex)
        fatal = True
        if not paper_tex.is_file():
            raise SystemExit("[FATAL] %s does not exist" % paper_tex)
    else:
        for candidate in (pathlib.Path(_CV_DIR).parent.parent.parent.parent / "paper_dist"
                          / "supplementary.tex",
                          pathlib.Path(_CV_DIR).parent.parent.parent / "supplementary.tex"):
            if candidate.is_file():
                paper_tex = candidate
                break
    if paper_tex is None:
        print("CHECK tab:scree=SKIP (supplementary.tex not found; pass --paper-tex)")
        print("CHECK tab:cv_p=SKIP (supplementary.tex not found; pass --paper-tex)")
    else:
        ok1 = compare("tab:scree", tex_s1, paper_tex)
        ok2 = compare("tab:cv_p", tex_s2, paper_tex)
        if not (ok1 and ok2) and fatal:
            return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
