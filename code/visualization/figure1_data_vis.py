#!/usr/bin/env python
"""Main-text Figure 1 (`fig:data_vis`) -> data_vis.jpeg: the 12-panel observation figure.

A 3 x 4 panel grid of the observed binary sea-ice field for March / June / September /
December of 2001 and 2013, and for January / April / July / October of 2026.  Every panel
is the same continuous blue map
(water = #084594, ice = #9ECAE1) with a normalised Gaussian smoothing of the 0/1 field,
so the ice/water boundary is a soft transition instead of a hard mosaic, and the outline
of the study domain is overlaid in grey.  `aspect='equal'` keeps every grid cell square.

Usage
-----
    python figure1_data_vis.py                       # writes the figure and its data file
    python figure1_data_vis.py --fig-out DIR --tab-out DIR   # scratch directories
    python figure1_data_vis.py --help

Data file: ``figure1_data_vis_data.csv`` (one row per drawn panel: which month it shows,
how many cells the domain has, how many of them are ice, and the range of the smoothed
field that was actually plotted).  The cell-level field itself is the shipped observation
cube ``code/data/seaice_list.npz`` (2001-01 ... 2026-10) indexed by the
``month_index`` column.
"""
import argparse

import _common
from _common import (plt, np, C_WATER, C_ICE, CMAP_ICE, SMOOTH_SIGMA,
                     load_seaice_data, smooth_domain)
from matplotlib.patches import Patch

# Panel selection.  The 1-based month index used below is m1 = (yr - 2001) * 12 + mo over
# the shipped 310-month cube (2001-01 ... 2026-10).  The 2001 and 2013 rows use the
# March / June / September / December grid.  That grid cannot be used for the 2026 row:
# under the same mapping its four panels would be (2026, 3), (2026, 6), (2026, 9) and
# (2026, 12), and 2026-12 is month 312 of a 310-month cube that stops at 2026-10, so those
# four months are not in the data at all.  The 2026 row is therefore drawn at (2026, 1),
# (2026, 4), (2026, 7) and (2026, 10), i.e. January / April / July / October, which puts
# 2026-10 -- the last month of the study window -- in the last panel.
PANELS = [(2001, 3), (2001, 6), (2001, 9), (2001, 12),
          (2013, 3), (2013, 6), (2013, 9), (2013, 12),
          (2026, 1), (2026, 4), (2026, 7), (2026, 10)]
# Display names aligned one-to-one with PANELS (a single March ... December list cannot be
# looked up by (mo - 3) // 3 once the rows use different months).
MONTH_NAMES = ['March', 'June', 'September', 'December',
               'March', 'June', 'September', 'December',
               'January', 'April', 'July', 'October']
X0, X1, Y0, Y1 = 51, 270, 101, 300       # data-domain crop drawn in every panel


def smooth_panel(seaice, rows, cols, m1):
    """The smoothed map of one month, exactly as the panel draws it."""
    fig = np.full((304, 448), np.nan)
    fig[rows, cols] = seaice[rows, cols, m1 - 1].astype(float)
    return smooth_domain(fig, SMOOTH_SIGMA)   # soft boundary of the binary map (see caption)


def draw_data_vis(seaice, rows, cols, boundary):
    f, axes = plt.subplots(3, 4, figsize=(11.8, 9.0))
    for ax, (yr, mo), name in zip(axes.ravel(), PANELS, MONTH_NAMES):
        m1 = (yr - 2001) * 12 + mo          # 1-based month index (starting 2001-01)
        fig = smooth_panel(seaice, rows, cols, m1)
        ax.imshow(fig[X0:X1, Y0:Y1].T, origin='lower',
                  extent=[X0, X1, Y0, Y1], aspect='equal',
                  interpolation='nearest', cmap=CMAP_ICE, vmin=0, vmax=1)
        ax.scatter(boundary[:, 0], boundary[:, 1], s=0.3, c='grey')
        ax.set_title(f'{name}, {yr}', fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)            # frame-less panel: no axes frame

    handles = [Patch(facecolor=C_WATER, label='water'),
               Patch(facecolor=C_ICE, label='ice')]
    f.legend(handles=handles, loc='lower center', ncol=2, frameon=False,
             fontsize=12, handlelength=1.6, handleheight=1.4)
    f.tight_layout(rect=[0, 0.045, 1, 1])
    return f


def panel_table(seaice, rows, cols):
    """One row per panel: data provenance and the range of the plotted smoothed field."""
    n_domain = int(len(rows))
    out = []
    for k, ((yr, mo), name) in enumerate(zip(PANELS, MONTH_NAMES), start=1):
        m1 = (yr - 2001) * 12 + mo
        fig = smooth_panel(seaice, rows, cols, m1)
        crop = fig[X0:X1, Y0:Y1]
        n_ice = int(np.nansum(seaice[rows, cols, m1 - 1]))
        out.append([k, yr, name, m1, n_domain, n_ice,
                    repr(n_ice / n_domain),
                    repr(float(np.nanmin(crop))), repr(float(np.nanmax(crop)))])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw main-text Figure 1 (data_vis.jpeg): the 12-panel observed '
                    'binary sea-ice figure for 2001/2013/2026 and its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    seaice, _V, _Tri, boundary = load_seaice_data()
    rows, cols = np.where(~np.isnan(seaice[:, :, 0]))

    f = draw_data_vis(seaice, rows, cols, boundary)
    fig_path = fig_out / 'data_vis.jpeg'
    f.savefig(fig_path, bbox_inches='tight', dpi=400)
    plt.close(f)

    csv_path = _common.data_path(tab_out, 'figure1_data_vis', 'csv')
    _common.write_csv(csv_path,
                      ['panel', 'year', 'month_name', 'month_index', 'n_domain_cells',
                       'n_ice_cells', 'ice_fraction', 'plot_min', 'plot_max'],
                      panel_table(seaice, rows, cols))
    print('figure->', fig_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
