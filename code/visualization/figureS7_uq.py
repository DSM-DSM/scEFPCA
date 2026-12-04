#!/usr/bin/env python
"""Supplementary Figure S7 (`fig:uq`) -> uncertainty.jpeg: 12-month forecast UQ surfaces.

A 3 x 4 panel grid of the one-step-ahead uncertainty of the forecast fit for the twelve
months, from the AR(2) residual-variance recursion plus the unit observation variance:

    UQ_t(x, y) = sqrt(var1_t * phi_1(x, y)^2 + var2_t * phi_2(x, y)^2 + 1),
    var_j,t    = k1^2 * var_j,t-1 + k2^2 * var_j,t-2 + var_j,0,

initialised by putting the common AR(2) residual variance var_j,0 (computed from the 298
fitted scores of the forecast fit) into both initial lags.  The colour scale
is the fixed range 1 ... 8 (1 is the analytic lower bound of the expression; on the
shipped v6 forecast 8 covers 99.60 % of the 20210 x 12 cells, so 0.40 % saturate, the
largest value being 10.29) on turbo, with explicit integer ticks.

Usage
-----
    python figureS7_uq.py
    python figureS7_uq.py --fig-out DIR --tab-out DIR
    python figureS7_uq.py --help

Data file: ``figureS7_uq_data.npz`` -- ``uq`` (20210, 12) with ``uq[:, i-1]`` the surface
of panel ``i`` in ``months`` (1 ... 12): the panels are panel numbers, not calendar month
numbers, and the forecast window runs from November 2025 to October 2026, so panel 1
(i = 1) is 2025-11 and panel 12 (i = 12) is 2026-10.  The file also holds the station
indices ``station_rows`` / ``station_cols`` (20210,) and the colour-scale ends
``uq_lo`` / ``uq_hi``.
"""
import argparse

import _common
from _common import (plt, np, SEAICE_RESULT, rebuild_basis, tile_panel,
                     uq_colormap, uq_tick_values, UQ_LO, UQ_HI)

T_TOTAL = 298
# Panel labels in panel order: panel i (1 ... 12) is the i-th month of the forecast window
# 2025-11 ... 2026-10, so the first label is November (2025-11) and the twelfth is
# October (2026-10).  A plain January ... December list would mislabel every panel.
MONTHS = ['November', 'December', 'January', 'February', 'March', 'April', 'May', 'June',
          'July', 'August', 'September', 'October']


def uq_surfaces():
    """The (20210, 12) UQ surfaces and the station grid of the forecast fit."""
    fit = np.load(SEAICE_RESULT / 'forecast' / 'fit.npz')
    _seaice, _B1, _Bt, (rows, cols) = rebuild_basis(T_TOTAL)
    alpha = np.asarray(fit['alphahat'], float).reshape(-1, 2)   # (298, 2)
    a1, a2 = alpha[:, 0], alpha[:, 1]
    k1, k2 = (float(fit['K'][0]), float(fit['K'][1]))
    var10 = float(np.sum((a1[2:] - k1 * a1[1:-1] - k2 * a1[:-2]) ** 2) / (T_TOTAL - 2))
    var20 = float(np.sum((a2[2:] - k1 * a2[1:-1] - k2 * a2[:-2]) ** 2) / (T_TOTAL - 2))
    phi = fit['Phihat']                                          # (20210, 2)
    var1 = [var10, var10]; var2 = [var20, var20]
    UQ = np.zeros((phi.shape[0], 12))
    for i in range(12):
        tmp1 = k1 ** 2 * var1[-1] + k2 ** 2 * var1[-2] + var10
        tmp2 = k1 ** 2 * var2[-1] + k2 ** 2 * var2[-2] + var20
        var1.append(tmp1); var2.append(tmp2)
        UQ[:, i] = np.sqrt(tmp1 * phi[:, 0] ** 2 + tmp2 * phi[:, 1] ** 2 + 1)
    return UQ, rows, cols


def draw_uncertainty(UQ, rows, cols):
    # Colour scale (range lo/hi plus palette) comes entirely from the shared constants:
    # UQ = sqrt(sum_j var_j * phi_j^2 + 1) >= 1, so 1.0 is exactly the smallest reachable
    # value and the permanently empty 0-1 band is dropped; 8.0 covers 99.60% of the
    # 20210 x 12 cells, so only 0.40% saturate, the largest value being 10.29.
    f, axes = plt.subplots(3, 4, figsize=(13, 10))
    uq_lo, uq_hi = UQ_LO, UQ_HI
    cmap_uq = uq_colormap()
    uq_ticks = uq_tick_values()
    im = None
    for i, ax in enumerate(axes.ravel()):
        im = tile_panel(ax, UQ[:, i], rows, cols, MONTHS[i], cmap_uq,
                        vmin=uq_lo, vmax=uq_hi)
    f.tight_layout(rect=[0, 0, 0.90, 1])
    cbar_ax = f.add_axes([0.92, 0.15, 0.015, 0.7])
    cb = f.colorbar(im, cax=cbar_ax)
    cb.set_ticks(uq_ticks)                              # colour-bar ticks given explicitly
    cb.set_ticklabels([f'{t:.1f}' for t in uq_ticks])   # labels all use one decimal
    cb.set_label('UQ', fontsize=9)
    cb.ax.tick_params(labelsize=8)
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw supplementary Figure S7 (uncertainty.jpeg): the twelve forecast '
                    'UQ surfaces of the sea-ice model, plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    UQ, rows, cols = uq_surfaces()
    print('UQ: min %.4f max %.4f mean %.4f' % (UQ.min(), UQ.max(), UQ.mean()))

    f = draw_uncertainty(UQ, rows, cols)
    fig_path = fig_out / 'uncertainty.jpeg'
    f.savefig(fig_path, bbox_inches='tight', dpi=400)
    plt.close(f)

    npz_path = _common.data_path(tab_out, 'figureS7_uq', 'npz')
    _common.write_npz(npz_path,
                      months=np.arange(1, 13, dtype=int), uq=UQ,
                      station_rows=np.asarray(rows), station_cols=np.asarray(cols),
                      uq_lo=np.float64(UQ_LO), uq_hi=np.float64(UQ_HI))
    print('figure->', fig_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
