# -*- coding: utf-8 -*-
"""Single reading entry point for the slimmed scalar tables
==========================================================

The supporting-material package does not include the raw checkpoints
(4000 npz files, about 962 GiB). It only includes the slimmed scalar tables under
``results_data/simulation_slim/``: one ``seed_scalars.csv`` per setting, one row per
seed, holding that seed's scalar results.

Directory and file naming::

    results_data/simulation_slim/
      bernoulli_LEM/T200_nt200/seed_scalars.csv
      bernoulli_LEM/T200_nt300/seed_scalars.csv
      ...
      poisson_VEM/T500_nt600/seed_scalars.csv

This module only *reads*: it makes no statistical decision (whether degenerate
solutions are dropped and how averages are taken is up to the caller).
All paths resolve through ``paths.SLIM_ROOT``; no absolute path is hard-coded.

Column contract: ``SLIM_COLUMNS`` has 24 columns in file order; after reading, the
frame's columns are exactly that list. ``seed/converged/diverged/iterEM`` are read as
integers (kept as float NaN only when the column contains empty cells),
``family/method`` are read as strings (kept verbatim as bernoulli/poisson and
LEM/VEM, never converted to numbers), ``error_head/cv_log`` stay strings, and every
other metric column is read as float with empty string mapped to NaN.
"""

import pandas as pd

from paths import SLIM_ROOT

# ---- constants (column order matches the slim table verbatim) ----
SLIM_COLUMNS = [
    'seed', 'family', 'method', 'n_time', 'n_per_time',
    'converged', 'diverged',
    'angle_rho', 'TMIAE_mean', 'TMIAE_pcpart', 'TMIAE_individual',
    'sigma', 'HJ1', 'HJ2', 'K1', 'K2', 'iterEM', 'final_criteria',
    'lambmus', 'lambmut', 'lambpc', 'time',
    'error_head', 'cv_log',
]

FAMILIES = ['bernoulli', 'poisson']
METHODS = ['LEM', 'VEM']
TS = [200, 500]
NTS = [200, 300, 400, 500, 600]

# 40 settings, ascending in family, method, T, nt
SETTING_NAMES = [
    (family, method, T, nt)
    for family in FAMILIES
    for method in METHODS
    for T in TS
    for nt in NTS
]

# type handling while reading
_INT_COLUMNS = ['seed', 'converged', 'diverged', 'iterEM']
_STR_COLUMNS = ['error_head', 'cv_log']
# family/method are label columns and must be read as strings (number conversion
# would turn the whole column into NaN)
_LABEL_COLUMNS = ['family', 'method']
_FLOAT_COLUMNS = [
    c for c in SLIM_COLUMNS if c not in _INT_COLUMNS + _STR_COLUMNS + _LABEL_COLUMNS
]

# the CSV may spell booleans as True/False (Python's textual form); map them to 1/0
_BOOL_TEXT = {'true': 1, 'false': 0, 't': 1, 'f': 0}

__all__ = [
    'SLIM_COLUMNS', 'FAMILIES', 'METHODS', 'TS', 'NTS', 'SETTING_NAMES',
    'setting_dir', 'setting_csv', 'iter_settings', 'load_setting', 'load_all',
]


def setting_dir(family, method, T, nt):
    """Return one setting's slim-table directory: SLIM_ROOT/{family}_{method}/T{T}_nt{nt}"""
    return SLIM_ROOT / f'{family}_{method}' / f'T{T}_nt{nt}'


def setting_csv(family, method, T, nt):
    """Return one setting's slim-table path: .../seed_scalars.csv"""
    return setting_dir(family, method, T, nt) / 'seed_scalars.csv'


def iter_settings():
    """Return the settings whose seed_scalars.csv exists, in SETTING_NAMES order.

    Useful for inspecting the tables setting by setting while they are still
    incomplete; when every table is mandatory use load_all(), which raises
    FileNotFoundError on a missing table.
    """
    return [s for s in SETTING_NAMES if setting_csv(*s).is_file()]


def _as_int(series):
    """Map boolean text to 1/0, then to numeric; int64 when the column has no empty
    cell, float with NaN otherwise."""
    s = series.str.strip().str.lower().replace(_BOOL_TEXT)
    values = pd.to_numeric(s.replace('', pd.NA), errors='coerce')
    if values.notna().all():
        return values.astype('int64')
    return values.astype('float64')


def load_setting(family, method, T, nt):
    """Read one setting's seed_scalars.csv and return a frame whose columns are exactly
    SLIM_COLUMNS.

    Missing file -> FileNotFoundError (never a silent empty frame).
    Columns differ from SLIM_COLUMNS (missing/extra/different order) -> ValueError
    listing the differences.
    """
    path = setting_csv(family, method, T, nt)
    if not path.is_file():
        raise FileNotFoundError(
            f'slim table missing: {path} '
            f'(run the step that produces the slim tables first; this module only reads)')

    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    columns = list(raw.columns)
    if columns != SLIM_COLUMNS:
        missing = [c for c in SLIM_COLUMNS if c not in columns]
        extra = [c for c in columns if c not in SLIM_COLUMNS]
        raise ValueError(
            f'slim table columns violate the contract: {path}\n  missing {missing}\n'
            f'  extra {extra}\n  actual column order {columns}')

    out = pd.DataFrame(index=raw.index)
    for name in SLIM_COLUMNS:
        if name in _STR_COLUMNS or name in _LABEL_COLUMNS:
            out[name] = raw[name].astype(str).str.strip()
        elif name in _INT_COLUMNS:
            out[name] = _as_int(raw[name])
        else:
            out[name] = pd.to_numeric(
                raw[name].astype(str).str.strip().replace('', pd.NA), errors='coerce')
    return out[SLIM_COLUMNS]


def load_all(families=None, methods=None, Ts=None, nts=None):
    """Stack all settings selected by the filters, returning SLIM_COLUMNS + ['setting'].

    A filter value of None means no restriction; every table goes through
    load_setting(), and any missing table raises FileNotFoundError (no silent skip).
    The ``setting`` column looks like ``bernoulli_VEM_T200_nt200``.
    """
    def _norm(value, allowed, label):
        if value is None:
            return list(allowed)
        if isinstance(value, (str, int)):
            value = [value]
        picked = [v for v in value]
        unknown = [v for v in picked if v not in allowed]
        if unknown:
            raise ValueError(f'{label} contains unknown values {unknown}, '
                             f'allowed values {list(allowed)}')
        return picked

    fams = _norm(families, FAMILIES, 'families')
    meths = _norm(methods, METHODS, 'methods')
    Ts_ = _norm(Ts, TS, 'Ts')
    nts_ = _norm(nts, NTS, 'nts')

    frames = []
    for family, method, T, nt in SETTING_NAMES:
        if family not in fams or method not in meths or T not in Ts_ or nt not in nts_:
            continue
        frame = load_setting(family, method, T, nt).copy()
        frame['setting'] = f'{family}_{method}_T{T}_nt{nt}'
        frames.append(frame)

    if not frames:
        raise ValueError(
            f'the filters match no setting: families={fams}, methods={meths}, '
            f'Ts={Ts_}, nts={nts_}')

    return pd.concat(frames, ignore_index=True)[SLIM_COLUMNS + ['setting']]


if __name__ == '__main__':
    present = iter_settings()
    print(f'SLIM_ROOT = {SLIM_ROOT}')
    print(f'SLIM_COLUMNS = {len(SLIM_COLUMNS)} columns, '
          f'SETTING_NAMES = {len(SETTING_NAMES)} settings')
    print(f'slim tables present: {len(present)}/{len(SETTING_NAMES)}')
    for name in present[:5]:
        print('  example directory:', setting_dir(*name))
