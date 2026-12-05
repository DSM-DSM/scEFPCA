#!/usr/bin/env python
"""Main-text Figure 6 (`fig:mean_func`) -> mean_functions.pdf: the two main effects of the fit.

Left  panel: the temporal main effect nu(t) = B_t theta_nu on the logit scale against
             time (January 2001 - October 2026, T = 310 months).
Right panel: the spatial main effect mu(x, y) = B_1 theta_mu on the logit scale as a map
             of the study domain (turbo, colour scale clipped to [-6, 6]; the cells beyond
             the scale are the permanently ice-covered and permanently open-water cells
             whose logit saturates).
Both are the additive main effects of gamma_t(x, y) = mu(x,y) + nu(t) + ...; see the
caption of `fig:mean_func`.  The bases are rebuilt exactly as in main_real_data.run.

Layout: left panel an axes rectangle with the intrinsic time-series geometry; right panel
a square map panel with the matplotlib default colour bar (`plt.colorbar(im, ax=ax, pad=0.02)`),
the same style as Figure 7.

Usage
-----
    python figure6_main_effects.py
    python figure6_main_effects.py --fig-out DIR --tab-out DIR
    python figure6_main_effects.py --help

Data file: ``figure6_main_effects_data.npz`` with the plotted arrays ``nu`` (310,) and
``mu`` (20210,), the station grid ``station_rows`` / ``station_cols``, the coefficient
vectors ``thetamu`` / ``thetanu``, and the calendar-month means of ``nu``.
"""
import argparse
import os

import _common
from _common import plt, np, DATA_DIR, SEAICE_RESULT

T_TOTAL = 310
N_STATIONS = 20210
MU_CLIP = 6.0                     # colour-scale limit of the spatial main effect

# data domain: 219 cells in x, 199 cells in y (same as Figure 7)
ASPECT = 199.0 / 219.0


def rebuild_bases():
    """B1 (normalised) and Bt exactly as main_real_data.run('analyze') builds them."""
    from main_real_data import build_temporal, D_ORDER, R_SMOOTH
    from models.basis_construction import construct_spatial_basis
    seaice = np.load(os.path.join(DATA_DIR, 'seaice_list.npz'))['data']
    V = np.load(os.path.join(DATA_DIR, 'V.npy'))
    Tri = np.load(os.path.join(DATA_DIR, 'Tri.npy')).astype(int)
    rows, cols = np.where(~np.isnan(seaice[:, :, 0]))
    stations = np.column_stack([rows + 1.0, cols + 1.0])
    sp = construct_spatial_basis(V, Tri, d=D_ORDER, r=R_SMOOTH, stations=stations)
    B1 = sp['basis']
    B1 = B1 / np.sqrt(B1[:, 0] @ B1[:, 0])          # first-column normalisation
    Bt, _ = build_temporal('analyze', T_TOTAL)
    return B1, Bt, rows, cols


def load_boundary():
    with open(os.path.join(DATA_DIR, 'boundary.txt')) as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith('"V1"')]
    return np.loadtxt([ln.replace('"', '') for ln in lines])[:, 1:3]


def main_effects():
    """nu(t), mu(x, y) and the station grid, from the analyze fit."""
    fit = np.load(os.path.join(SEAICE_RESULT, 'analyze', 'fit.npz'))
    B1, Bt, rows, cols = rebuild_bases()
    assert B1.shape == (len(rows), len(fit['thetamu']))
    assert Bt.shape == (T_TOTAL, len(fit['thetanu']))
    mu = B1 @ fit['thetamu'].astype(float)           # (n,)   logit scale
    nu = Bt @ fit['thetanu'].astype(float)           # (T,)   logit scale
    return nu, mu, rows, cols, fit['thetamu'], fit['thetanu']


def draw_main_effects(nu, mu, rows, cols, boundary):
    fig_w, fig_h = 8.6, 4.2
    # left panel: time series; y0 leaves room for the panel title above
    L_X, L_Y, L_W = 0.105, 0.17, 0.335
    L_H = 0.62
    # right panel: map with the intrinsic aspect ratio of the domain (aspect='equal'
    # inside imshow).  plt.colorbar(ax=...) later shrinks the panel to make room for the
    # bar (observed factor ~0.83 on the height), so start from a proportionally larger box
    # and re-centre after the bar is drawn.
    CB_SHRINK = 0.83
    R_H = L_H / CB_SHRINK
    R_W = R_H * (fig_h / fig_w) / ASPECT
    R_X = 0.555

    f = plt.figure(figsize=(fig_w, fig_h))
    ax_l = f.add_axes([L_X, L_Y, L_W, L_H])
    ax_r = f.add_axes([R_X, L_Y, R_W, L_H])

    # ---- left: temporal main effect ----
    ts = np.arange(T_TOTAL)
    ax_l.plot(ts, nu, lw=1.1, color='#B2182B')
    xpad = 1.5
    ypad = 0.05 * (nu.max() - nu.min())
    ax_l.set_xlim(-xpad, T_TOTAL - 1 + xpad)
    ax_l.set_ylim(nu.min() - ypad, nu.max() + ypad)
    ax_l.set_xticks([0, 60, 120, 180, 240, 309])
    ax_l.set_xticklabels(['2001', '2006', '2011', '2016', '2021', '2026'], fontsize=8)
    ax_l.tick_params(axis='both', which='major', pad=6, labelsize=8)
    ax_l.set_xlabel('Year', fontsize=9, labelpad=8)
    ax_l.set_ylabel(r'$\widehat{\nu}(t)$', fontsize=11, labelpad=10)
    ax_l.set_title(r'Temporal main effect $\widehat{\nu}(t)$', fontsize=11, pad=8)

    # ---- right: spatial main effect map ----
    fig2 = np.full((304, 448), np.nan)
    fig2[rows, cols] = mu
    im = ax_r.imshow(fig2[51:270, 101:300].T, origin='lower',
                     extent=[51, 270, 101, 300], vmin=-MU_CLIP, vmax=MU_CLIP,
                     aspect='equal', interpolation='nearest', cmap='turbo')
    ax_r.scatter(boundary[:, 0], boundary[:, 1], s=0.6, c='grey')
    ax_r.set_title(r'Spatial main effect $\widehat{\mu}(x,y)$', fontsize=11, pad=8)
    ax_r.set_xticks([]); ax_r.set_yticks([])
    cbar = f.colorbar(im, ax=ax_r, pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    # colour bar has shrunk ax_r vertically; re-align its TOP with the left panel's top
    # so that the two panel titles sit on the same baseline
    b_r = ax_r.get_position().bounds
    top_l = L_Y + L_H
    ax_r.set_position([R_X, top_l - b_r[3], b_r[2], b_r[3]])

    for ax in (ax_l, ax_r):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # geometry self-check: the two panel titles must sit on the same baseline
    f.canvas.draw()
    b_l, b_r = ax_l.get_position().bounds, ax_r.get_position().bounds
    t_l = ax_l.title.get_window_extent().y0
    t_r = ax_r.title.get_window_extent().y0
    print('panel geometry: left %s right %s  title baseline diff %.3f px' % (b_l, b_r, abs(t_l - t_r)))
    assert abs(t_l - t_r) < 0.5, (t_l, t_r)
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw main-text Figure 6 (mean_functions.pdf): the temporal and spatial '
                    'main effects of the sea-ice analyze fit, plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    nu, mu, rows, cols, thetamu, thetanu = main_effects()
    months = np.arange(T_TOTAL) % 12
    clim = np.array([nu[months == m].mean() for m in range(12)])
    over, under = mu > MU_CLIP, mu < -MU_CLIP
    print('nu(t): min %.4f max %.4f;  calendar-month means Jan..Dec: %s'
          % (nu.min(), nu.max(), ' '.join('%.3f' % v for v in clim)))
    print('mu(x,y): min %.4f max %.4f;  beyond +%.0f: %d cells (%.2f%%);  beyond -%.0f: %d cells (%.2f%%)'
          % (mu.min(), mu.max(), MU_CLIP, over.sum(), 100 * over.mean(),
             MU_CLIP, under.sum(), 100 * under.mean()))

    boundary = load_boundary()
    f = draw_main_effects(nu, mu, rows, cols, boundary)
    fig_path = fig_out / 'mean_functions.pdf'
    f.savefig(fig_path, dpi=400)
    plt.close(f)

    npz_path = _common.data_path(tab_out, 'figure6_main_effects', 'npz')
    _common.write_npz(npz_path, nu=nu, mu=mu,
                      station_rows=np.asarray(rows), station_cols=np.asarray(cols),
                      thetamu=np.asarray(thetamu), thetanu=np.asarray(thetanu),
                      calendar_month_means=clim)
    print('figure->', fig_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
