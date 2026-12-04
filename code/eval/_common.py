#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared helpers for the three numbered table scripts of the paper.

Working layout of this directory (code/eval/):
    _common.py            this file: slim-table reading, statistics, cell
                          formatting, main.tex table parsing, write_combined()
    table1_bernoulli.py   Table 1 of main.tex, label tab:simulation
    table2_poisson.py     Table 2 of main.tex, label tab:poisson
    table3_forecast.py    Table 3 of main.tex, label tab:forecast_whole_year

Agreed convention for Table 1 and Table 2 (fixed, must not change; it is the
convention that reproduces the 240 published numbers):
    for each setting take every seed, drop only the seeds whose metric is NaN,
    take the mean of what is left and report sd(ddof=1)/sqrt(n) as the standard
    error.  No MAD trimming and no rejection of degenerate solutions
    (HJ2 < 0.01).
    PA = angle_rho, MIAE mu = TMIAE_mean, MIAE gamma = TMIAE_individual.

This module only reads results_data/simulation_slim/ through code/slim_io.py
(falling back to an equivalent built-in reader) and never touches checkpoints.
"""

from __future__ import annotations

import sys
import pathlib

# Make code_dist/code importable so that `from paths import ...` and
# `from slim_io import ...` work from any current working directory.
_CODE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import csv
import io
import math
import os
import re

import numpy as np

from paths import SLIM_ROOT, TAB_OUT

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FAMILIES = ("bernoulli", "poisson")
METHODS = ("LEM", "VEM")
N_TIMES = (200, 500)
N_PER_TIMES = (200, 300, 400, 500, 600)

# The three metrics: (output name, slimming-table column)
METRIC_SPEC = (
    ("PA", "angle_rho"),
    ("mu", "TMIAE_mean"),
    ("gam", "TMIAE_individual"),
)

# The paper labels of the two simulation tables.
LABEL_TO_TABLE = (
    ("tab:simulation", "bernoulli"),
    ("tab:poisson", "poisson"),
)

CSV_NEWLINE = "\n"

# Paper values carry 4 decimals, so the rounding error is bounded by 5e-5.
MISMATCH_TOL = 1e-4


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def default_slim() -> str:
    return str(SLIM_ROOT)


def default_tables() -> str:
    return str(TAB_OUT)


def setting_csv(family, method, T, nt, slim=None) -> pathlib.Path:
    """Path of one setting's slimming table: {slim}/{family}_{method}/T{T}_nt{nt}/seed_scalars.csv."""
    root = pathlib.Path(slim) if slim else pathlib.Path(SLIM_ROOT)
    return root / f"{family}_{method}" / f"T{T}_nt{nt}" / "seed_scalars.csv"


# ---------------------------------------------------------------------------
# Slimming-table reading
# ---------------------------------------------------------------------------

_SLIM_IO = None
_SLIM_IO_TRIED = False


def slim_io_module():
    """code/slim_io.py when importable, else None (built-in reader is used)."""
    global _SLIM_IO, _SLIM_IO_TRIED
    if not _SLIM_IO_TRIED:
        _SLIM_IO_TRIED = True
        try:
            import slim_io as _mod
            _SLIM_IO = _mod
        except Exception:
            _SLIM_IO = None
    return _SLIM_IO


def _float_from_text(text) -> float:
    s = str(text).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return float("nan")
    return float(s)


def to_float_array(values) -> np.ndarray:
    """Convert a column of strings / numbers into a float array, '' -> NaN."""
    out = []
    for v in values:
        if v is None:
            out.append(float("nan"))
        elif isinstance(v, (int, float, np.integer, np.floating)):
            out.append(float(v))
        else:
            out.append(_float_from_text(v))
    return np.asarray(out, dtype=float)


def read_csv_columns(path) -> dict:
    """Read a slim table with the csv module; returns {column: [raw text]}."""
    cols = {}
    with io.open(str(path), "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        names = reader.fieldnames or []
        for name in names:
            cols[name] = []
        for row in reader:
            for name in names:
                cols[name].append(row[name])
    return cols


def read_column(path, column, setting=None):
    """Return (np.ndarray of the column, source tag) for one slim table.

    slim_io.load_setting(family, method, T, nt) is preferred (it validates the
    column contract); the built-in CSV reader is the equivalent fallback.  Both
    give the same statistics up to the last floating-point digit.
    """
    mod = slim_io_module()
    if mod is not None and setting is not None:
        try:
            frame = mod.load_setting(*setting)
            return to_float_array(list(frame[column])), "slim_io"
        except Exception:
            pass
    cols = read_csv_columns(path)
    if column not in cols:
        raise KeyError("slimming table is missing column %s: %s"
                       % (column, path))
    return to_float_array(cols[column]), "fallback"


# ---------------------------------------------------------------------------
# Statistics and cell formatting
# ---------------------------------------------------------------------------

def mean_se(arr: np.ndarray):
    """Mean over the non-NaN samples and SE = sd(ddof=1)/sqrt(n)."""
    valid = arr[~np.isnan(arr)]
    n = int(valid.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = float(valid.mean())
    if n < 2:
        return m, float("nan"), n
    se = float(valid.std(ddof=1) / math.sqrt(n))
    return m, se, n


def fmt_float(v) -> str:
    """Full-precision text for the CSV files (empty cell for NaN)."""
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    if math.isnan(f):
        return ""
    return repr(f)


def fmt4(v) -> str:
    """4-decimal text for the TeX cells (empty cell for NaN)."""
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    if math.isnan(f):
        return ""
    return "%.4f" % f


def fmt_cell(mean, se) -> str:
    """'mean (se)' with 4 decimals, as printed in the paper."""
    return "%s (%s)" % (fmt4(mean), fmt4(se))


# ---------------------------------------------------------------------------
# Recompute the 40 settings of Table 1 + Table 2
# ---------------------------------------------------------------------------

def compute_rows(slim=None, families=FAMILIES):
    """Return (rows, sources) for every (family, method, T, nt) setting.

    Rows come out in family -> method -> T -> nt order, one dict per setting
    with n_valid, {PA,mu,gam}_{mean,se}.
    """
    rows = []
    sources = set()
    for family in families:
        for method in METHODS:
            for T in N_TIMES:
                for nt in N_PER_TIMES:
                    path = setting_csv(family, method, T, nt, slim)
                    if not path.is_file():
                        raise FileNotFoundError(
                            "missing slimming table: %s" % path)
                    row = {"family": family, "method": method, "T": T,
                           "nt": nt}
                    for out_name, column in METRIC_SPEC:
                        arr, src = read_column(str(path), column,
                                               (family, method, T, nt))
                        sources.add(src)
                        m, se, n = mean_se(arr)
                        row[out_name + "_mean"] = m
                        row[out_name + "_se"] = se
                        row[out_name + "_n"] = n
                    row["n_valid"] = row["PA_n"]
                    rows.append(row)
    return rows, sources


# ---------------------------------------------------------------------------
# main.tex parsing
# ---------------------------------------------------------------------------

ROW_RE = re.compile(r"([-\d.]+)\s*\(\s*([-\d.]+)\s*\)")
MULTIROW_RE = re.compile(r"\\multirow\{\d+\}\{\*\}\{([^{}]+)\}")


def extract_table_block(tex: str, label: str) -> str:
    r"""Anchor on \label{...}: walk back to the nearest \begin{table}, then
    forward to the first \end{table}.

    The label also occurs in body \ref commands, so the block has to be
    located this way instead of by the literal position of the label.
    """
    pos = tex.find("\\label{%s}" % label)
    if pos < 0:
        raise ValueError("label %s not found in main.tex" % label)
    begin = tex.rfind("\\begin{table}", 0, pos)
    if begin < 0:
        raise ValueError("no \\begin{table} before label %s" % label)
    end = tex.find("\\end{table}", pos)
    if end < 0:
        raise ValueError("no \\end{table} after label %s" % label)
    return tex[begin:end + len("\\end{table}")]


def parse_table_rows(block: str) -> list:
    """Parse one six-column table body into (T, m, method, PA, mu, gam) rows."""
    rows = []
    cur_T = None
    cur_m = None
    for raw in block.splitlines():
        line = raw.strip()
        if "&" not in line:
            continue
        if "\\multicolumn" in line or "\\midrule" in line and "&" not in line:
            continue
        if "\\caption" in line or "\\label" in line:
            continue
        cells = [c.strip() for c in line.split("&")]
        if len(cells) < 6:
            continue
        # The T / m cells either read \multirow{10}{*}{200} or are empty and
        # carry over from the row above.
        m_t = MULTIROW_RE.search(cells[0])
        if m_t:
            cur_T = int(m_t.group(1))
        elif cells[0] == "":
            pass
        else:
            continue  # header rows and other non-data rows
        m_m = MULTIROW_RE.search(cells[1])
        if m_m:
            cur_m = int(m_m.group(1))
        method_cell = cells[2].replace("\\textbf", "").strip()
        method = None
        for cand in METHODS:
            if cand in method_cell:
                method = cand
                break
        if method is None:
            continue
        nums = []
        ok = True
        for k in (3, 4, 5):
            mm = ROW_RE.search(cells[k])
            if not mm:
                ok = False
                break
            nums.append((float(mm.group(1)), float(mm.group(2))))
        if not ok:
            continue
        if cur_T is None or cur_m is None:
            continue
        rows.append({
            "T": cur_T, "nt": cur_m, "method": method,
            "PA_mean": nums[0][0], "PA_se": nums[0][1],
            "mu_mean": nums[1][0], "mu_se": nums[1][1],
            "gam_mean": nums[2][0], "gam_se": nums[2][1],
        })
    return rows


def load_paper_tables(paper_tex) -> dict:
    """Return {family: {(T, nt, method): row}} read from main.tex."""
    if not os.path.isfile(paper_tex):
        raise FileNotFoundError("main.tex not found: %s" % paper_tex)
    with io.open(paper_tex, "r", encoding="utf-8") as fh:
        tex = fh.read()
    paper = {}
    for label, family in LABEL_TO_TABLE:
        block = extract_table_block(tex, label)
        rows = parse_table_rows(block)
        if len(rows) != 20:
            raise ValueError("%s parsed into %d rows (expected 20)"
                             % (label, len(rows)))
        paper[family] = {(r["T"], r["nt"], r["method"]): r for r in rows}
    return paper


# ---------------------------------------------------------------------------
# CSV writers (used by write_combined and by the two simulation scripts)
# ---------------------------------------------------------------------------

REPRODUCED_COLUMNS = ["family", "T", "nt", "method", "n_valid",
                      "PA_mean", "PA_se", "mu_mean", "mu_se",
                      "gam_mean", "gam_se"]

COMPARE_COLUMNS = ["family", "T", "nt", "method", "metric",
                   "recomputed_mean", "paper_mean", "absdiff_mean",
                   "recomputed_se", "paper_se", "absdiff_se"]


def write_reproduced_csv(rows, path) -> None:
    """Write table12_reproduced.csv (40 rows, one per simulation setting)."""
    with io.open(str(path), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter=",", lineterminator=CSV_NEWLINE,
                       quoting=csv.QUOTE_MINIMAL)
        w.writerow(REPRODUCED_COLUMNS)
        for r in rows:
            w.writerow([r["family"], r["T"], r["nt"], r["method"],
                        r["n_valid"],
                        fmt_float(r["PA_mean"]), fmt_float(r["PA_se"]),
                        fmt_float(r["mu_mean"]), fmt_float(r["mu_se"]),
                        fmt_float(r["gam_mean"]), fmt_float(r["gam_se"])])


def write_setting_csv(rows, path, m_header="m") -> None:
    """Write the per-table support CSV (table1_*.csv / table2_*.csv)."""
    columns = ["T", m_header, "method", "n_valid",
               "PA_mean", "PA_se", "mu_mean", "mu_se",
               "gam_mean", "gam_se"]
    with io.open(str(path), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter=",", lineterminator=CSV_NEWLINE,
                       quoting=csv.QUOTE_MINIMAL)
        w.writerow(columns)
        for r in rows:
            w.writerow([r["T"], r["nt"], r["method"], r["n_valid"],
                        fmt_float(r["PA_mean"]), fmt_float(r["PA_se"]),
                        fmt_float(r["mu_mean"]), fmt_float(r["mu_se"]),
                        fmt_float(r["gam_mean"]), fmt_float(r["gam_se"])])


def build_compare_rows(rows, paper) -> tuple:
    """Return (compare_rows, max_absdiff, mismatches).

    One compare row carries the mean of a (setting, metric) pair, the next one
    carries its standard error, so 40 settings x 3 metrics x 2 = 240 rows.
    """
    compare = []
    diffs = []
    for r in rows:
        key = (r["T"], r["nt"], r["method"])
        prow = paper.get(r["family"], {}).get(key)
        if prow is None:
            raise ValueError("paper table is missing row: %s T%d m%d %s"
                             % (r["family"], r["T"], r["nt"], r["method"]))
        for out_name, _ in METRIC_SPEC:
            rmean = r[out_name + "_mean"]
            rse = r[out_name + "_se"]
            pmean = float(prow[out_name + "_mean"])
            pse = float(prow[out_name + "_se"])
            for kind, rv, pv in (("mean", rmean, pmean),
                                 ("se", rse, pse)):
                entry = {"family": r["family"], "T": r["T"], "nt": r["nt"],
                         "method": r["method"], "metric": out_name,
                         "recomputed_mean": "", "paper_mean": "",
                         "absdiff_mean": "", "recomputed_se": "",
                         "paper_se": "", "absdiff_se": ""}
                if kind == "mean":
                    entry["recomputed_mean"] = fmt_float(rv)
                    entry["paper_mean"] = repr(pv)
                    entry["absdiff_mean"] = (fmt_float(abs(rv - pv))
                                             if not math.isnan(rv) else "")
                else:
                    entry["recomputed_se"] = fmt_float(rv)
                    entry["paper_se"] = repr(pv)
                    entry["absdiff_se"] = (fmt_float(abs(rv - pv))
                                           if not math.isnan(rv) else "")
                compare.append(entry)
                if math.isnan(rv):
                    diffs.append((entry, float("nan")))
                else:
                    diffs.append((entry, abs(rv - pv)))
    available = [d for (_e, d) in diffs if not math.isnan(d)]
    max_abs = max(available) if available else float("nan")
    mismatches = [(e, d) for (e, d) in diffs
                  if math.isnan(d) or d > MISMATCH_TOL]
    return compare, max_abs, mismatches


def write_compare_csv(compare, path) -> None:
    """Write table12_compare.csv (240 rows of {mean, se} comparisons)."""
    with io.open(str(path), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter=",", lineterminator=CSV_NEWLINE,
                       quoting=csv.QUOTE_MINIMAL)
        w.writerow(COMPARE_COLUMNS)
        for r in compare:
            w.writerow([r["family"], r["T"], r["nt"], r["method"],
                        r["metric"], r["recomputed_mean"], r["paper_mean"],
                        r["absdiff_mean"], r["recomputed_se"], r["paper_se"],
                        r["absdiff_se"]])


def write_combined(rows, out_dir=None, paper_tex=None) -> dict:
    """Write the two cross-table files shared by table1 and table2 scripts.

    table12_reproduced.csv is always written from the 40 settings;
    table12_compare.csv (240 rows) is written only when paper_tex is given.
    Calling it from either simulation script gives byte-identical files.
    """
    out = pathlib.Path(out_dir) if out_dir else pathlib.Path(TAB_OUT)
    out.mkdir(parents=True, exist_ok=True)
    rep_path = out / "table12_reproduced.csv"
    write_reproduced_csv(rows, rep_path)
    info = {"rows": len(rows), "reproduced": str(rep_path),
            "compare": None, "cells": 0,
            "max_absdiff": float("nan"), "mismatches": []}
    if paper_tex:
        paper = load_paper_tables(paper_tex)
        compare, max_abs, mismatches = build_compare_rows(rows, paper)
        cmp_path = out / "table12_compare.csv"
        write_compare_csv(compare, cmp_path)
        info.update({"compare": str(cmp_path), "cells": len(compare),
                     "max_absdiff": max_abs, "mismatches": mismatches})
    return info


# ---------------------------------------------------------------------------
# TeX table body of Table 1 / Table 2
# ---------------------------------------------------------------------------

def tex_table_body(rows, generator) -> str:
    """Table body in the layout of tab:simulation / tab:poisson in main.tex.

    Six columns, every cell 'mean (se)' with 4 decimals, grouped by T and m
    with \\multirow and \\cline.
    """
    rows = sorted(rows, key=lambda r: (r["T"], r["nt"],
                                       0 if r["method"] == "LEM" else 1))
    L = []
    L.append("%% Automatically generated by %s from the slimming tables."
             % generator)
    L.append("% Cells are 'mean (se)' with 4 decimals; the convention is "
             "documented in code/eval/_common.py.")
    L.append("\\begin{tabular}{cccccc}")
    L.append("    \\hline")
    L.append("    \\multicolumn{1}{c}{$T$} & \\multicolumn{1}{c}{$m$} & "
             "\\multicolumn{1}{c}{Method} & \\multicolumn{1}{c}{PA} & "
             "\\multicolumn{1}{c}{MIAE $\\mu_t(x,y)$} & "
             "\\multicolumn{1}{c}{MIAE $\\gamma_t(x,y)$} \\\\ \\midrule")
    first_T = True
    for T in N_TIMES:
        block = [r for r in rows if r["T"] == T]
        if not block:
            continue
        if not first_T:
            L.append("    \\hline")
        first_T = False
        n_t = len(block)
        for i, r in enumerate(block):
            if i == 0:
                cell_t = "\\multirow{%d}{*}{%d}" % (n_t, T)
            else:
                cell_t = ""
            if i % 2 == 0:
                cell_m = "\\multirow{2}{*}{%d}" % r["nt"]
            else:
                cell_m = ""
            line = "    %-24s & %-22s & %-9s & %s & %s & %s \\\\" % (
                cell_t, cell_m, r["method"],
                fmt_cell(r["PA_mean"], r["PA_se"]),
                fmt_cell(r["mu_mean"], r["mu_se"]),
                fmt_cell(r["gam_mean"], r["gam_se"]))
            if i % 2 == 0:
                line += " \\cline{3-6}"
            elif i == n_t - 1:
                line += " \\hline"
            else:
                line += " \\cline{2-6}"
            L.append(line)
    L.append("\\end{tabular}")
    return "\n".join(L) + "\n"
