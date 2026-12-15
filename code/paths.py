# -*- coding: utf-8 -*-
"""Central path registry of the package (single source of truth)
==============================================================

Every directory convention of the paper's supporting-material package ``code_dist``
is defined here. All other modules take their paths from this file, so the code base
hard-codes no absolute path and therefore travels as a self-contained tree, using only
the directory names defined in this file.
Every constant is a ``pathlib.Path`` and can be joined on any platform.

Directory layout (relative to ``code_dist``; this file is ``code_dist/code/paths.py``)::

    code_dist/
      code/                 = PKG_ROOT (directory holding this file)
        data/               = DATA_DIR   small data shipped with the package (6 files)
        models/ estimation/ settings/ results/ tests/
        eval/               the three table scripts (table1 .. table3) plus the CV summary
        visualization/      the figure scripts (figure1 .. figure8, S1 .. S8)
      results_data/         = RESULT_DATA
        simulation_slim/    = SLIM_ROOT  slimmed scalar tables (shipped with the package)
        simulation_run/     = RUN_ROOT   raw checkpoint root (not shipped)
        seaice/             = SEAICE_RESULT  sea ice real-data results
      output/
        figures/            = FIG_OUT
        tables/             = TAB_OUT

The former ``results_data/simulation_summaries`` directory is no longer released: its
content is fully reproducible from ``results_data/simulation_slim`` with the table
scripts of ``code/eval/``, so no constant points at it any more.
"""

from pathlib import Path

# ---- inside the package ----
PKG_ROOT = Path(__file__).resolve().parent          # code_dist/code
DIST_ROOT = PKG_ROOT.parent                          # code_dist
DATA_DIR = PKG_ROOT / 'data'

# ---- result data (raw checkpoints stay out of the package, slim tables ship with it) ----
RESULT_DATA = DIST_ROOT / 'results_data'
SLIM_ROOT = RESULT_DATA / 'simulation_slim'          # slim scalar tables (read by slim_io)
SEAICE_RESULT = RESULT_DATA / 'seaice'               # sea ice real-data analysis results
RUN_ROOT = RESULT_DATA / 'simulation_run'            # raw checkpoint root (large, not shipped)

# ---- products ----
FIG_OUT = DIST_ROOT / 'output' / 'figures'
TAB_OUT = DIST_ROOT / 'output' / 'tables'

__all__ = [
    'PKG_ROOT', 'DIST_ROOT', 'DATA_DIR',
    'RESULT_DATA', 'SLIM_ROOT', 'SEAICE_RESULT', 'RUN_ROOT',
    'FIG_OUT', 'TAB_OUT', 'ensure_out',
]


def ensure_out():
    """Create the figure/table output directories (idempotent); return (FIG_OUT, TAB_OUT)."""
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    return FIG_OUT, TAB_OUT


if __name__ == '__main__':
    for name in __all__[:-1]:
        print(f'{name:14s} = {globals()[name]}')
