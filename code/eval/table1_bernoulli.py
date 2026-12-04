#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Table 1 of the paper (main.tex, label tab:simulation): the Bernoulli case.

This script handles the 20 Bernoulli settings only, i.e.
T in {200, 500} x m in {200, 300, 400, 500, 600} x method in {LEM, VEM}.

Outputs, all inside the tables output directory (default paths.TAB_OUT):
    table1_bernoulli.csv   20 rows: T,m,method,n_valid,{PA,mu,gam}_{mean,se}
    table1_bernoulli.tex   the table body in the layout of tab:simulation
    table12_reproduced.csv /
    table12_compare.csv    the two cross-table files shared with
                           table2_poisson.py; the compare file is written only
                           when --paper-tex is given.  write_combined() is
                           idempotent, so running either script (or both)
                           leaves byte-identical files.

The convention is documented in _common.py: every seed of a setting is used,
only seeds whose metric is NaN are dropped, and the standard error is
sd(ddof=1)/sqrt(n).  No MAD trimming and no rejection of HJ2 < 0.01.

Usage:
    python table1_bernoulli.py
    python table1_bernoulli.py --paper-tex ../../paper_dist/main.tex
"""

from __future__ import annotations

import sys
import pathlib

# Make this directory importable so `import _common` works from any cwd.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import io
import os

import _common as common

FAMILY = "bernoulli"
GENERATOR = "code/eval/table1_bernoulli.py"


def fmt_row(r) -> str:
    return ("T=%d m=%d %-3s n=%3d  PA=%s  mu=%s  gam=%s"
            % (r["T"], r["nt"], r["method"], r["n_valid"],
               common.fmt_cell(r["PA_mean"], r["PA_se"]),
               common.fmt_cell(r["mu_mean"], r["mu_se"]),
               common.fmt_cell(r["gam_mean"], r["gam_se"])))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Recompute Table 1 (tab:simulation, Bernoulli case) from "
                    "the slimming tables and write its CSV, its TeX body and "
                    "the shared table12_reproduced.csv / table12_compare.csv")
    ap.add_argument("--slim", default=None,
                    help="simulation_slim directory (default paths.SLIM_ROOT)")
    ap.add_argument("--out-dir", default=None,
                    help="tables output directory (default paths.TAB_OUT)")
    ap.add_argument("--paper-tex", "--main-tex", dest="paper_tex", default=None,
                    help="path to main.tex; enables the 240-number comparison "
                         "and the table12_compare.csv file (default: no "
                         "comparison)")
    args = ap.parse_args(argv)

    slim = os.path.abspath(args.slim) if args.slim else common.default_slim()
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else common.default_tables()
    paper_tex = os.path.abspath(args.paper_tex) if args.paper_tex else None
    os.makedirs(out_dir, exist_ok=True)

    if common.slim_io_module() is None:
        print("[note] code/slim_io.py not importable, built-in equivalent "
              "reader used")
    else:
        print("[note] slim_io imported, slim tables read through "
              "slim_io.load_setting")

    # All 40 settings are needed by write_combined(); this script reports and
    # exports the 20 Bernoulli ones.
    rows, sources = common.compute_rows(slim=slim)
    mine = [r for r in rows if r["family"] == FAMILY]
    if len(mine) != 20:
        print("[FATAL] Bernoulli selection has %d rows (expected 20)"
              % len(mine))
        return 2

    csv_path = os.path.join(out_dir, "table1_bernoulli.csv")
    common.write_setting_csv(mine, csv_path, m_header="m")

    tex_path = os.path.join(out_dir, "table1_bernoulli.tex")
    with io.open(tex_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(common.tex_table_body(mine, GENERATOR))

    combined = common.write_combined(rows, out_dir, paper_tex)

    for r in mine:
        print("  " + fmt_row(r))
    print("-" * 72)
    print("read_source=%s" % ",".join(sorted(sources)))
    print("rows=%d (family=%s)" % (len(mine), FAMILY))
    print("wrote=%s" % os.path.basename(csv_path))
    print("wrote=%s" % os.path.basename(tex_path))
    print("wrote=%s rows=%d" % (os.path.basename(combined["reproduced"]),
                                combined["rows"]))
    if combined["compare"]:
        print("wrote=%s cells=%d max_absdiff=%r mismatches=%d"
              % (os.path.basename(combined["compare"]), combined["cells"],
                 combined["max_absdiff"], len(combined["mismatches"])))
        if combined["mismatches"]:
            print("[WARN] cells whose difference exceeds %g:"
                  % common.MISMATCH_TOL)
            for entry, diff in combined["mismatches"]:
                print("   - %s T%d m%d %s %s %s diff=%r"
                      % (entry["family"], entry["T"], entry["nt"],
                         entry["method"], entry["metric"],
                         "mean" if entry["recomputed_mean"] else "se", diff))
    else:
        print("[note] --paper-tex not given: paper comparison skipped")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
