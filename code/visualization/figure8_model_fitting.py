#!/usr/bin/env python
"""Main-text Figure 8 (`fig:model_fitting`) -> model_fitting.jpeg + model_fitting2.jpeg.

Two four-panel figures of the sea-ice fit:
  model_fitting.jpeg  -- the observed binary ice/water map of March / September 2013 and
                         March / September 2026 (not smoothed: the ice/water boundary keeps
                         its true grid shape), water/ice legend on the right;
  model_fitting2.jpeg -- the estimated ice probability of the same four months, all four
                         panels on the shared 0-1 colour scale with a "prob" colour bar.

Both figures use a fixed canvas and fixed axes rectangles (no tight_layout, no
bbox_inches) so the two rows line up when inserted at the same width in the paper: the
panel aspect ratio follows the data domain 199:219, so that imshow with aspect='equal'
exactly fills the rectangle.

Usage
-----
    python figure8_model_fitting.py
    python figure8_model_fitting.py --fig-out DIR --tab-out DIR
    python figure8_model_fitting.py --help

Data file: ``figure8_model_fitting_data.npz`` with the arrays the eight panels draw:
``months`` (4,) month indices, ``observed`` (4, 20210) binary 0/1 observations,
``prob`` (4, 20210) estimated ice probabilities, and the station indices
``station_rows`` / ``station_cols`` (20210,) that place a row on the 304 x 448 grid.
"""
import argparse
import os

import _common
from _common import plt, np, DATA_DIR, SEAICE_RESULT, tile_panel
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle

T_TOTAL = 310
N_STATIONS = 20210

# ============ layout constants of Figure 8 (shared so both figures have the same size) ============
FIG_SIZE = (13.6, 3.6)
PANEL_X0, PANEL_DX = 0.015, 0.2175
PANEL_Y0 = 0.170
PANEL_W = 0.196
# the panel aspect ratio follows the data domain 199:219, so that imshow with aspect=equal
# exactly fills the rectangle
PANEL_H = PANEL_W * (FIG_SIZE[0] / FIG_SIZE[1]) * (199.0 / 219.0)
LEGEND_X = 0.880
CBAR_X = 0.884

# Month selection.  The stored number is the 1-BASED month number of the 310-month cube
# (2001-01 ... 2026-10); the drawn column is m1 - 1, i.e. the 0-based index with
# i <-> 2001-01 + i months.  Calendar check of the four panels:
#   147 -> 0-based 146 -> 2013-03   153 -> 0-based 152 -> 2013-09
#   303 -> 0-based 302 -> 2026-03   309 -> 0-based 308 -> 2026-09
# (0-based 146 = 2001-01 + 146 months = 2013-03, not 2013-04: the -1 in the index
#  expressions below is what removes the 1-based offset.  Confirmed on the cube by the
#  ice fraction of the four columns: 146 is 0.832, 152 is 0.393, 302 is 0.815 and 308 is
#  0.360 -- the two March columns are ice-rich and the two September columns are not.)
MONTHS = [(147, 'Data in Mar., 2013'), (153, 'Data in Sep., 2013'),
          (303, 'Data in Mar., 2026'), (309, 'Data in Sep., 2026')]
MONTHS_PROB = [(147, 'Estimated Ice Probability in Mar., 2013'),
               (153, 'Estimated Ice Probability in Sep., 2013'),
               (303, 'Estimated Ice Probability in Mar., 2026'),
               (309, 'Estimated Ice Probability in Sep., 2026')]
OBS_CMAP = ListedColormap(['#084594', '#9ECAE1'])   # 0=water, 1=ice
PROB_CMAP = LinearSegmentedColormap.from_list('seaice_blues', ['#084594', '#9ECAE1'])


def observed_panels(seaice, rows, cols):
    """The four observed fields the top figure draws, in panel order."""
    return np.stack([seaice[rows, cols, m1 - 1].astype(float) for m1, _t in MONTHS])


def estimated_probability():
    """The full probability cube and the four fields the bottom figure draws."""
    fit = np.load(os.path.join(SEAICE_RESULT, 'analyze', 'fit.npz'))
    gamma = np.asarray(fit['gammahat'], float)
    prob = 1.0 / (1.0 + np.exp(-gamma)).reshape(T_TOTAL, -1)
    return np.stack([prob[m1 - 1] for m1, _t in MONTHS])


def draw_model_fitting(observed, rows, cols):
    """Four panels of observed data.

    The data are binary 0/1, so they are not smoothed: the ice/water boundary keeps its
    true grid shape.  0(water)->dark blue, 1(ice)->light blue, with a water/ice legend on
    the right.
    """
    f = plt.figure(figsize=FIG_SIZE)
    for i, (m1, title) in enumerate(MONTHS):
        ax = f.add_axes([PANEL_X0 + i * PANEL_DX, PANEL_Y0, PANEL_W, PANEL_H])
        tile_panel(ax, observed[i], rows, cols, title, OBS_CMAP,
                   vmin=0, vmax=1, smooth=None)

    # water / ice legend: as tall as the panels, placed to the right of the fourth panel
    ax_lg = f.add_axes([LEGEND_X, PANEL_Y0 + 0.46 * PANEL_H, 0.115, 0.30 * PANEL_H])
    ax_lg.set_axis_off()
    ax_lg.add_patch(Rectangle((0.00, 0.60), 0.34, 0.30, facecolor='#084594',
                              edgecolor='black', linewidth=0.4))
    ax_lg.add_patch(Rectangle((0.00, 0.06), 0.34, 0.30, facecolor='#9ECAE1',
                              edgecolor='black', linewidth=0.4))
    ax_lg.text(0.42, 0.75, 'water', fontsize=8, va='center', ha='left')
    ax_lg.text(0.42, 0.21, 'ice', fontsize=8, va='center', ha='left')
    ax_lg.set_xlim(0, 1); ax_lg.set_ylim(0, 1)
    return f


def draw_model_fitting2(prob_panels, rows, cols):
    """Four panels of estimated ice probability.

    The probability is a continuous quantity, so the panels are smooth by themselves; all
    four share the [0,1] colour scale and a prob colour-bar legend, which is what makes
    them comparable across panels.
    """
    f = plt.figure(figsize=FIG_SIZE)
    im = None
    for i, (m1, title) in enumerate(MONTHS_PROB):
        ax = f.add_axes([PANEL_X0 + i * PANEL_DX, PANEL_Y0, PANEL_W, PANEL_H])
        im = tile_panel(ax, prob_panels[i], rows, cols, title, PROB_CMAP,
                        vmin=0.0, vmax=1.0)

    # prob colour bar: shares the panel baseline, slightly shorter, ticks 0.25 / 0.50 / 0.75
    cax = f.add_axes([CBAR_X, PANEL_Y0 + 0.06 * PANEL_H, 0.013, 0.88 * PANEL_H])
    cb = f.colorbar(im, cax=cax)
    # the colour bar also labels both ends 0 and 1, so the reader knows the range without the caption
    cb.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cb.set_ticklabels(['0', '0.25', '0.50', '0.75', '1'])
    cb.ax.tick_params(labelsize=8, pad=3)
    cb.ax.set_title('prob', fontsize=8, pad=6)
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw main-text Figure 8 (model_fitting.jpeg + model_fitting2.jpeg): '
                    'observed ice/water and estimated ice probability of four months, '
                    'plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    seaice = np.load(os.path.join(DATA_DIR, 'seaice_list.npz'))['data']
    mask = ~np.isnan(seaice[:, :, 0])
    rows, cols = np.where(mask)

    observed = observed_panels(seaice, rows, cols)
    prob_panels = estimated_probability()

    f1 = draw_model_fitting(observed, rows, cols)
    fig1 = fig_out / 'model_fitting.jpeg'
    f1.savefig(fig1, dpi=400)
    plt.close(f1)

    f2 = draw_model_fitting2(prob_panels, rows, cols)
    fig2 = fig_out / 'model_fitting2.jpeg'
    f2.savefig(fig2, dpi=400)
    plt.close(f2)

    npz_path = _common.data_path(tab_out, 'figure8_model_fitting', 'npz')
    _common.write_npz(npz_path,
                      months=np.array([m1 for m1, _t in MONTHS]),
                      observed=observed, prob=prob_panels,
                      station_rows=np.asarray(rows), station_cols=np.asarray(cols))
    print('figure->', fig1)
    print('figure->', fig2)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
