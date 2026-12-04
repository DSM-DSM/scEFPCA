#!/usr/bin/env python
"""Main-text Figure 5 (`fig:domain_seaice`) -> onemap.pdf: study domain and triangulation.

The Arctic study domain filled in light ice blue, the outline of the coastline in grey,
the triangulation vertices and edges in blue, and the four place labels with arrows
(Bering Strait, Greenland Island, Canada, Russia).  The view window keeps the published figure's
45:270 x 101:310 range (it must contain the whole triangulation: vertex x_min = 48.6 and
y_max = 300.6 exceed the data window 51:270 x 101:300), centred vertically on the published
window centre 205.5 with the proportional height.

Usage
-----
    python figure5_domain_seaice.py
    python figure5_domain_seaice.py --fig-out DIR --tab-out DIR
    python figure5_domain_seaice.py --help

Data file: ``figure5_domain_seaice_data.csv`` -- one table with a ``kind`` column:
``vertex`` rows carry the 21 sea-ice triangulation vertices (x, y), ``boundary`` rows the
3326 coastline points (x, y) drawn as grey dots, ``triangle_edge`` rows the 69 drawn mesh
segments (x, y -> x2, y2).
"""
import argparse

import _common
from _common import (plt, np, C_ICE, load_seaice_data)
from matplotlib.colors import ListedColormap

XLIM = (45.0, 270.0)
ASP = 219.0 / 199.0


def draw_onemap(seaice, V, Tri, boundary):
    fig2d = np.full((304, 448), np.nan)
    fig2d[~np.isnan(seaice[:, :, 0])] = 1.0

    # Published panel: 7x7in, image over 45:270 x 101:310, fill "#9ECAE1"
    # the data cell centres sit on integer coordinates -> they cover 44.5..270.5 / 100.5..310.5
    # x keeps 45:270 (it must hold the triangle vertex at x_min=48.6 and the
    # Bering Strait label); y is centred on the window centre 205.5 with a proportional
    # height (225/1.1005), so the frame aspect ratio equals that of the data figure
    # (51:270 x 101:300 -> 219/199); only blank margins are cropped, no content is lost
    xlim = XLIM
    asp = ASP
    yh = (xlim[1] - xlim[0]) / asp
    ylim = (205.5 - yh / 2, 205.5 + yh / 2)

    f, ax = plt.subplots(figsize=(8.0, 7.5))
    ax.imshow(fig2d[44:270, 100:310].T, origin='lower',
              extent=[44.5, 270.5, 100.5, 310.5], aspect='equal',
              interpolation='nearest', cmap=ListedColormap([C_ICE]),
              vmin=0, vmax=1)
    ax.scatter(boundary[:, 0], boundary[:, 1], s=1.2, c='grey')
    ax.scatter(V[:, 0], V[:, 1], s=4.0, c='blue')
    for i in range(len(Tri)):
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            ax.plot([V[Tri[i, a], 0], V[Tri[i, b], 0]],
                    [V[Tri[i, a], 1], V[Tri[i, b], 1]],
                    color='blue', lw=1.8, solid_capstyle='round')

    # Labels and arrows -- positions follow the published figure item by item (about 20pt on a 7in canvas)
    txt = dict(fontsize=19, clip_on=False)
    arr = dict(arrowstyle='->', color='black', lw=1.8, clip_on=False)
    ax.annotate('Bering Strait', xy=(65, 277), xytext=(45, 300),
                ha='left', va='center', arrowprops=arr, **txt)
    ax.annotate('Greenland Island', xy=(160, 130), xytext=(160, 108),
                ha='left', va='center', arrowprops=dict(
                    arrowstyle='->', color='black', lw=1.8,
                    connectionstyle='arc3,rad=0', shrinkA=2, shrinkB=0),
                **txt)
    ax.annotate('Canada', xy=(75, 135), xytext=(45, 120),
                ha='left', va='center', arrowprops=dict(
                    arrowstyle='->', color='black', lw=1.8,
                    shrinkA=2, shrinkB=0), **txt)
    ax.annotate('Russia', xy=(215, 275), xytext=(210, 290),
                ha='left', va='center', arrowprops=dict(
                    arrowstyle='->', color='black', lw=1.8,
                    shrinkA=2, shrinkB=0), **txt)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    f.tight_layout(pad=0.4)
    return f


def drawing_table(V, Tri, boundary):
    """What the panel draws: vertices, coastline points and the mesh segments."""
    rows = [['vertex', repr(float(x)), repr(float(y)), '', ''] for x, y in V]
    rows += [['boundary', repr(float(x)), repr(float(y)), '', ''] for x, y in boundary]
    for i in range(len(Tri)):
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            rows.append(['triangle_edge',
                         repr(float(V[Tri[i, a], 0])), repr(float(V[Tri[i, a], 1])),
                         repr(float(V[Tri[i, b], 0])), repr(float(V[Tri[i, b], 1]))])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw main-text Figure 5 (onemap.pdf): study domain, coastline, '
                    'triangulation and place labels, plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    seaice, V, Tri, boundary = load_seaice_data()
    f = draw_onemap(seaice, V, Tri, boundary)
    fig_path = fig_out / 'onemap.pdf'
    f.savefig(fig_path, bbox_inches='tight', dpi=400)   # embedded bitmaps at 400 dpi
    plt.close(f)

    csv_path = _common.data_path(tab_out, 'figure5_domain_seaice', 'csv')
    _common.write_csv(csv_path, ['kind', 'x', 'y', 'x2', 'y2'],
                      drawing_table(V, Tri, boundary))
    print('figure->', fig_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
