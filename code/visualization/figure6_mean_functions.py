#!/usr/bin/env python
"""Main-text Figure 6 (`fig:mean_func`) -> mean_functions.pdf: the two averaged-probability panels.

Left  panel: the spatially averaged ice probability p_bar(t) = (1/n) * sum_i p_t(x_i, y_i)
             against time (January 2001 - October 2026).
Right panel: the time-averaged ice probability p_bar(x, y) = (1/T) * sum_t p_t(x, y) as a
             map of the study domain, colour scale 0-1 (turbo).
with p_t(x, y) = 1 / (1 + exp(-gamma_t(x, y))) and n = 20,210 locations, T = 310 months,
exactly as the caption of `fig:mean_func` states.

Layout: explicit axes rectangles (both panels identical), no top/right frame, year ticks
2001 ... 2026, both panels at the intrinsic aspect ratio 199/219 of the data domain.

Note on provenance: this is the probability version of Figure 6 that the manuscript
actually carries.  The main-effects version (nu(t) + a spatial main-effect map) that the
older combined plotting script also knew how to draw is *not* the paper's Figure 6 and is
therefore not reproduced here.

Usage
-----
    python figure6_mean_functions.py
    python figure6_mean_functions.py --fig-out DIR --tab-out DIR
    python figure6_mean_functions.py --help

Data file: ``figure6_mean_functions_data.npz`` with the plotted arrays:
``p_bar_t`` (310,) and ``p_bar_s`` (20210,), plus the station indices ``station_rows`` /
``station_cols`` (20210,) that place ``p_bar_s`` on the 304 x 448 grid.
"""
import argparse
import os

import _common
from _common import plt, np, DATA_DIR, SEAICE_RESULT

T_TOTAL = 310
N_STATIONS = 20210

# data domain: 219 cells in x, 199 cells in y
DOM_W, DOM_H = 219.0, 199.0
ASPECT = DOM_H / DOM_W

FIG_W, FIG_H = 8.6, 4.0
W_FRAC = 0.335
H_FRAC = W_FRAC * (FIG_W / FIG_H) * ASPECT
Y0 = 0.175
LEFT_X = 0.105
RIGHT_X = 0.555
CBAR_X, CBAR_W = 0.915, 0.013


def load_boundary():
    with open(os.path.join(DATA_DIR, 'boundary.txt')) as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith('"V1"')]
    return np.loadtxt([ln.replace('"', '') for ln in lines])[:, 1:3]


def averaged_probability():
    """p_bar(t) over the stations and p_bar(x, y) over the months, from the analyze fit."""
    fit = np.load(os.path.join(SEAICE_RESULT, 'analyze', 'fit.npz'))
    rows, cols = fit['rows'], fit['cols']
    G = fit['gammahat'].reshape(T_TOTAL, N_STATIONS).astype(float)
    P = 1.0 / (1.0 + np.exp(-G))            # p_t(x,y)
    return P.mean(1), P.mean(0), rows, cols     # left panel, right panel, station grid


def draw_mean_functions(p_bar_t, p_bar_s, rows, cols, boundary):
    f = plt.figure(figsize=(FIG_W, FIG_H))
    ax_l = f.add_axes([LEFT_X, Y0, W_FRAC, H_FRAC])
    ax_r = f.add_axes([RIGHT_X, Y0, W_FRAC, H_FRAC])
    ax_c = f.add_axes([CBAR_X, Y0, CBAR_W, H_FRAC])

    # ---- left: spatially averaged probability against time ----
    ts = np.arange(T_TOTAL)
    ax_l.plot(ts, p_bar_t, lw=1.2)
    ax_l.set_title('Spatially Averaged Probability', fontsize=11, pad=8)
    xpad = 1.5
    ypad = 0.04 * (p_bar_t.max() - p_bar_t.min())
    ax_l.set_xlim(-xpad, T_TOTAL - 1 + xpad)
    ax_l.set_ylim(p_bar_t.min() - ypad, p_bar_t.max() + ypad)
    ax_l.set_xticks([0, 60, 120, 180, 240, 309])
    ax_l.set_xticklabels(['2001', '2006', '2011', '2016', '2021', '2026'], fontsize=8)
    ax_l.tick_params(axis='both', which='major', pad=6, labelsize=8)
    ax_l.set_xlabel('Year', fontsize=9, labelpad=8)
    ax_l.set_ylabel(r'$\bar{p}(t)$', fontsize=10, labelpad=10)

    # ---- right: time-averaged probability map ----
    fig2 = np.full((304, 448), np.nan)
    fig2[rows, cols] = p_bar_s
    im = ax_r.imshow(fig2[51:270, 101:300].T, origin='lower',
                     extent=[51, 270, 101, 300], aspect='equal',
                     interpolation='nearest', cmap='turbo', vmin=0.0, vmax=1.0)
    ax_r.scatter(boundary[:, 0], boundary[:, 1], s=0.6, c='grey')
    ax_r.set_title('Time-Averaged Probability', fontsize=11, pad=8)
    ax_r.set_xticks([]); ax_r.set_yticks([])

    cbar = f.colorbar(im, cax=ax_c)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(['0', '0.25', '0.50', '0.75', '1'])
    cbar.ax.tick_params(labelsize=8, pad=3)

    ax_l.spines['top'].set_visible(False)
    ax_l.spines['right'].set_visible(False)
    ax_r.spines['top'].set_visible(False)
    ax_r.spines['right'].set_visible(False)

    # geometry self-check: both panel rectangles (y0/width/height) must agree and the two
    # titles must sit on the same baseline
    b_l, b_r = ax_l.get_position().bounds, ax_r.get_position().bounds
    for name, i in (('y0', 1), ('width', 2), ('height', 3)):
        assert abs(b_l[i] - b_r[i]) < 1e-9, (name, b_l, b_r)
    f.canvas.draw()
    t_l = ax_l.title.get_window_extent().y0
    t_r = ax_r.title.get_window_extent().y0
    print('panel geometry identical; title baseline diff %.3f px' % abs(t_l - t_r))
    assert abs(t_l - t_r) < 0.5
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw main-text Figure 6 (mean_functions.pdf): spatially averaged '
                    'probability curve and time-averaged probability map, plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    p_bar_t, p_bar_s, rows, cols = averaged_probability()
    print('p_bar(t): min %.4f max %.4f mean %.4f'
          % (p_bar_t.min(), p_bar_t.max(), p_bar_t.mean()))
    print('p_bar(x,y): min %.4f max %.4f mean %.4f'
          % (p_bar_s.min(), p_bar_s.max(), p_bar_s.mean()))

    boundary = load_boundary()
    f = draw_mean_functions(p_bar_t, p_bar_s, rows, cols, boundary)
    fig_path = fig_out / 'mean_functions.pdf'
    f.savefig(fig_path, dpi=400)
    plt.close(f)

    npz_path = _common.data_path(tab_out, 'figure6_mean_functions', 'npz')
    _common.write_npz(npz_path, p_bar_t=p_bar_t, p_bar_s=p_bar_s,
                      station_rows=np.asarray(rows), station_cols=np.asarray(cols))
    print('figure->', fig_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
