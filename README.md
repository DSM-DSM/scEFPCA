# scEFPCA

Code and data for the manuscript *Exponential-Family Principal Component Analysis
of Two-Dimensional Functional Data with Serial Correlation*.

<!-- On publication, turn the title above into a link to the article, e.g.
     [*Exponential-Family Principal Component Analysis of Two-Dimensional
     Functional Data with Serial Correlation*](https://doi.org/10.xxxx/xxxxxxx) -->

---

## Reproducibility at a glance

**Every table and every figure in the manuscript and its supplement can be
regenerated from this repository in well under a minute, without re-running a
single simulation or model fit.**

| Item | Where it comes from | Wall time |
|:---:|:---|:---:|
| Table 1, Table 2 | `code/eval/table1_bernoulli.py`, `table2_poisson.py` | 3.3 s |
| Table 3 | `code/eval/table3_forecast.py` | 0.1 s |
| Figures 1–8 | `code/visualization/figure1_*.py` … `figure8_*.py` | 14 s |
| Supplementary Figures 1–8 | `code/visualization/figureS1_*.py` … `figureS8_*.py` | 11 s |
| **All of the above** | | **≈ 27 s** |

This is deliberate. The final RUC NLL rerun took roughly **3,600 CPU-hours** in
total; the earlier full-checkpoint campaign, archived separately, produced about
**960 GiB** of raw output (see [What you should and should not run](#what-you-should-and-should-not-run)).
Re-running that campaign is not a reasonable request to make of a reader, a
referee, or a reviewer's laptop. The campaign results are therefore shipped here
in a compact form — one CSV per setting, one row per replicate, 24 scalar
summaries per row, 4,000 rows in total, 1.27 MB — and **every number that appears
in the manuscript is recomputed from those CSVs by the code in this repository**.
The same holds for the sea-ice application: the fitted objects are shipped, and
the figures are drawn from them directly.

In other words, the reproducibility claim we make is the strong one: it is not
"the code that produced the results is available", it is "you can regenerate the
results themselves, and check them against the manuscript, in half a minute".

---

## Requirements

The final RUC NLL rerun used Python 3.10.20. The reproducibility checks below
were tested with the package versions listed here. Install the dependencies with

```bash
pip install -r code/requirements.txt
```

| Package | Version tested |
|:---:|:---:|
| numpy | 2.1.3 |
| scipy | 1.17.1 |
| pandas | 2.3.3 |
| matplotlib | 3.10.0 |
| joblib | 1.4.2 |
| tqdm | 4.67.3 |

No compiler and no external solver is needed: the whole pipeline is pure Python
plus numpy/scipy.

---

## Quick check

From the repository root:

```bash
python verify_local.py
```

This runs ten checks — dependencies, byte-compilation of all modules, the built-in
unit tests, integrity of the shipped data (SHA-256 against `INDEX.csv`), table
reproduction, the plotting chain, and a one-second end-to-end simulation — and
prints `PASS`/`FAIL` for each, exiting non-zero if anything fails. It takes about
a minute and it is the fastest way to confirm that the repository works on your
machine.

Add `--paper /path/to/paper` if you also want it to compare the regenerated
tables against the manuscript's `.tex` sources, and `--full` to redraw all
nineteen figures instead of a representative subset.

---

## What you should and should not run

The repository contains four tiers of code with very different costs. **Tiers A
and B are the ones to run.**

| Tier | What it does | Command | Measured cost | Run it? |
|:---:|:---|:---|:---:|:---:|
| **A** | Regenerates every table and figure from the shipped estimates | `python code/eval/table1_bernoulli.py` (etc.) | **≈ 27 s total** | **Yes — this is the point of the package** |
| **B** | End-to-end smoke test: one synthetic data set, one short fit | `python code/main_simu.py --n-time 4 --nt 200 --n-simu 1 --skip-cv --max-iter 5 --lambmus 1 --lambmut 1 --lambpc 1 --results-dir ./smoke_out` | **1.4 s** | **Yes** |
| **C** | The real-data fits (Arctic sea ice, 20,210 spatial cells × 310 months, G02202 v6) | `python code/main_real_data.py --mode analyze` | **≈ 72 min**: about 54 s per EM iteration × 79 iterations (analyze) / 58 s × 62 (forecast) on one core, at the CV-selected penalty $\lambda = (1, 10, 10^4)$ | Only if you need a fresh fit; the fitted objects are shipped |
| **D** | Archived full-checkpoint simulation driver (pre-NLL criterion; final rerun used `code/eval/run_nll_cv.py` and `code/eval/run_nll_pool.py`) | `bash code/run_paper_simulations.sh` | **≈ 3,556 CPU-hours** (≈ 148 days on one core) for the final RUC NLL rerun; ≈ 960 GiB only for the archived pre-rerun full-checkpoint campaign | **No.** Not on a laptop, not on a workstation |

Because everything in Tier A runs off shipped data, **you never need Tier D to
check the manuscript** — and that is exactly why the results are shipped the way
they are.

### Why Tier D is so expensive

The manuscript's simulation study is 40 settings — two exponential families
(Bernoulli, Poisson) × two estimators (VEM, LEM) × two values of the number of
time points (200, 500) × five values of the number of spatial observations per
time point (200, 300, 400, 500, 600) — each run with 100 independent replicates,
so 4,000 fits in total. In the final RUC NLL rerun, a replicate takes about
1.6 minutes on average in the cheapest setting and about 2.9 hours on average in
the most expensive setting; the single longest replicate took about 5.9 hours:

| Setting | Cost of one replicate | Cost of its 100 replicates |
|:---:|:---:|:---:|
| Bernoulli, LEM, T=200, m=200 (cheapest mean) | 92.8 s | 2.6 h |
| Poisson, LEM, T=500, m=600 (most expensive mean) | 10,511.7 s (2.9 h) | 292 h |
| All 40 settings together | — | **≈ 3,556 CPU-hours** |

The campaign was run in parallel across many cores, so its wall-clock time was a
small fraction of that; a single machine would need months.

---

## Repository layout

```
scEFPCA/                       <- this repository
├── README.md
├── verify_local.py            <- the ten-check verifier
├── code/
│   ├── main_simu.py                 # entry point: one simulation setting
│   ├── main_real_data.py            # entry point: Arctic sea-ice analysis / forecast
│   ├── run_paper_simulations.sh     # batch driver for the full campaign (Tier D)
│   ├── requirements.txt
│   ├── paths.py                     # all output locations in one place
│   ├── slim_io.py                   # reader for the shipped per-replicate tables
│   ├── models/                      # bases, triangulation, data generation, CV
│   ├── estimation/                  # EM engine: VEM, LEM, shared core, bridge
│   ├── settings/                    # the configuration used for each case
│   ├── results/                     # checkpoint I/O and summary statistics
│   ├── data/                        # small inputs: triangle lattice, boundary, sea-ice mask
│   ├── tests/                       # 8 self-contained unit tests
│   ├── eval/                        # one script per manuscript table (Tables 1-3) plus the CV summary
│   └── visualization/               # one script per manuscript figure
├── results_data/
│   ├── simulation_slim/             # 40 per-setting tables, 4,000 rows, 24 columns
│   ├── simulation_timing_ruc.csv    # per-seed RUC NLL timing (CV wall + final-fit driver time)
│   │   └── INDEX.csv                # row/byte/SHA-256 index of every table
│   ├── seaice/                      # fitted sea-ice objects (analyze, forecast) and cv/ (J, p and penalty selection)
│   └── plot_cache/                  # the arrays behind Supplementary Figures 1–6
├── output/                          # regenerated artifacts (created on demand)
│   ├── figures/                     # the 19 figure files, with the names used in the manuscript
│   └── tables/                      # table bodies, comparison CSVs, per-figure plot data
```

Every script can be invoked from any working directory; they resolve their data
and output paths relative to `paths.py`.

---

## Reproducing each table and figure

All commands below are run from the repository root and write into `output/`. Tables produce a CSV of the underlying numbers plus a `.tex` table body
that can be dropped straight into the manuscript; figures produce the file under
the exact name the manuscript's `\includegraphics` refers to.

### Manuscript

| Item | Command | Output | Expected check |
|:---:|:---|:---|:---|
| Table 1 | `python code/eval/table1_bernoulli.py` | `table1_bernoulli.{csv,tex}` | 20 rows × 6 columns |
| Table 2 | `python code/eval/table2_poisson.py` | `table2_poisson.{csv,tex}` | 20 rows × 6 columns |
| Table 3 | `python code/eval/table3_forecast.py` | `table3_forecast.{csv,tex}` | 12 monthly percentages, 2025-11 … 2026-10 |
| CV summary CSVs | `python code/eval/cv_summary.py` | `cv_selected_points.csv`, `cv_selected_folds_misclass.csv`, `cv_selected_folds_logloss.csv` | rebuilt from the five shipped CV slices |
| Figure 1 | `python code/visualization/figure1_data_vis.py` | `data_vis.jpeg` | — |
| Figure 2 | `python code/visualization/figure2_tri_sim.py` | `tri_sim.pdf` | 288 × 288 pt, 12 text items |
| Figure 3 | `python code/visualization/figure3_cputime_T200.py` | `CPUtime_binary.pdf`, `CPUtime_poisson.pdf` | — |
| Figure 4 | `python code/visualization/figure4_cputime_T500.py` | `CPUtime_binary_500.pdf`, `CPUtime_poisson_500.pdf` | — |
| Figure 5 | `python code/visualization/figure5_domain_seaice.py` | `onemap.pdf` | — |
| Figure 6 | `python code/visualization/figure6_main_effects.py` | `mean_functions.pdf` | — |
| Figure 7 | `python code/visualization/figure7_pc_functions.py` | `pc_functions.pdf` | — |
| Figure 8 | `python code/visualization/figure8_model_fitting.py` | `model_fitting.jpeg`, `model_fitting2.jpeg` | — |

### Supplement

| Item | Command | Output |
|:---:|:---|:---|
| Supplementary Figure 1 | `python code/visualization/figureS1_simu_mean.py` | `mean_py.pdf` |
| Supplementary Figure 2 | `python code/visualization/figureS2_simu_pc.py` | `PrincipalComponent_py.pdf` |
| Supplementary Figure 3 | `python code/visualization/figureS3_simu_prob.py` | `probability_py.pdf` |
| Supplementary Figure 4 | `python code/visualization/figureS4_poisson_mean.py` | `Poisson_mean_py.pdf` |
| Supplementary Figure 5 | `python code/visualization/figureS5_poisson_pc.py` | `Poisson_PrincipalComponent_py.pdf` |
| Supplementary Figure 6 | `python code/visualization/figureS6_poisson_gamma.py` | `Poisson_gamma_py.pdf` |
| Supplementary Figure 7 | `python code/visualization/figureS7_scree.py` | `scree.pdf` |
| Supplementary Figure 8 | `python code/visualization/figureS8_uq.py` | `uncertainty.jpeg` |

To regenerate everything at once:

```bash
for f in code/eval/table*.py code/visualization/figure*.py; do python "$f" || break; done
```

### Checking your output against the manuscript

All three main-text table scripts can check themselves against the manuscript sources:

```bash
python code/eval/table1_bernoulli.py --paper-tex /path/to/main.tex
python code/eval/table2_poisson.py  --paper-tex /path/to/main.tex
python code/eval/table3_forecast.py
```

The first two parse `tab:simulation` and `tab:poisson` out of `main.tex`, compare
all **240 published numbers** (40 rows × 3 metrics × mean and standard error), and
report the largest absolute deviation. On this repository it is

```
cells=240  max_absdiff=4.990213902733576e-05  mismatches=0
```

i.e. agreement at the level of the manuscript's own rounding. The third reads the
shipped `results_data/seaice/forecast/forecast_results.csv` (twelve monthly
accuracies at five decimals, 2025-11 … 2026-10), cross-checks every value against
the full-precision `acc` array of `forecast.npz`, and rounds half-up to the one
decimal of Table 3; it stops if any month would round differently from the two
sources.

### Per-figure plot data

Each figure script also writes the numbers it plots into `output/tables/` under
its own name — `figure3_cputime_T200_data.csv`, `figureS1_simu_mean_data.npz`, and
so on — so that the data behind any panel can be inspected or re-plotted
independently of the drawing code. Tabular payloads are CSV; surface payloads are
compressed NPZ (a 200 × 1976 grid would be unwieldy as text).

---

## The shipped data

### `results_data/simulation_slim/` — the simulation study

One CSV per setting, 100 rows per CSV, one row per replicate, 24 columns:
convergence flags, the estimation error measures, the eigenvalues and the fitted
smoothing parameters, the three MIAE metrics, the final-fit driver time, and the
NLL-selected tuning log.
`INDEX.csv` records the row count, byte size and SHA-256 of every table, so
corruption or truncation is detectable in one pass.

The CPU-time data behind Figures 3 and 4 are shipped separately in
`results_data/simulation_timing_ruc.csv` (4,000 rows): `cv_wall_s` is the CV-only
wall time, `final_driver_time_s` is the final-fit driver time and `total_time_s`
adds them for VEM (70 CV fits + 1 final fit) or equals the final-fit time for LEM.
`code/visualization/_common.py:cpu_series` averages `total_time_s` over non-diverged
seeds and divides VEM by 71, reproducing the values of the main-text CPU-time figures.
The summary statistics in Tables 1 and 2 are computed from these rows by
`code/slim_io.py` and `code/eval/`: for each setting and each metric, the mean and
the standard error `sd(ddof=1)/sqrt(n)` over all replicates whose metric is not
NaN, with diverged replicates dropped implicitly through their NaN metrics. No
trimming, no outlier removal, no exclusion of any kind.

### `results_data/seaice/` — the Arctic sea-ice application

The fitted `analyze` and `forecast` objects, the forecast array and the twelve
monthly forecast scores. All the sea-ice figures (1, 5–8 and Supplementary
Figure 7) are drawn from these objects.

`results_data/seaice/cv/` holds the selection of the number of FPCs $J$, the order
$p$ of the AR model and the penalty parameters behind those fits. The manuscript
uses the single fit at $J_{\max}=4$, $p_{\max}=4$ for the scree plot (and reads off
$J=2$) and reports $(J,p)=(2,2)$ as the selected model. The five $(J,p)$ points
behind that description are the $p$ axis at $J=2$ (that is $p=1,\dots,4$) and the
point $(J,p)=(4,4)$. Their raw tiles are shipped under `cv/raw/`, one file per
point:

| File | Content |
|:---:|:---|
| `raw/cv_slice_J2_p1.csv` .. `raw/cv_slice_J4_p4.csv` | the raw tiles of the five points: 27 penalty triples $(\lambda_s,\lambda_t,\lambda_{pc})$ x 5 folds = 135 rows each; one row is one (penalty, fold) fit, with the raw `n_misclass`, `n_cell_months`, `n_logloss`, the iteration count, the divergence flag and the tile id |

Every fold holds out 4,042 spatial cells and therefore contributes
$4{,}042 \times 310 = 1{,}253{,}020$ cell-months; the five folds of a complete
penalty group partition the full $20{,}210 \times 310 = 6{,}265{,}100$
cell-months. `code/eval/cv_summary.py` recomputes the optimum of every
point and writes three summary tables:

| File | Content |
|:---:|:---|
| `cv_selected_points.csv` | one row per point: the optimum under the reported NLL (log-loss) criterion and the coinciding misclassification optimum, with raw `n_misclass` and `n_logloss`, both rates (denominator 6,265,100), the fold standard error and the iteration statistics |
| `cv_selected_folds_misclass.csv` | the five folds of every optimum: 25 rows with `n_train`, `n_test`, `n_cell_months`, raw `n_misclass`, the fold rate, the iteration count and the divergence flag |
| `cv_selected_folds_logloss.csv` | the same 25 folds: held-out Bernoulli log-loss |

The selected combination is $J=2$, $p=2$ and $\lambda=(1,10,10^4)$: 314,906 of the
6,265,100 held-out cell-months are misclassified (rate 0.05026), and the same
combination also minimises the held-out log-loss (775,357.029, rate 0.12376), so
the two criteria agree. It is the combination behind the shipped `analyze` and
`forecast` fits.

`cv_scree_p4.csv` is the input of Supplementary Figure S.7: one row, the fit with
$J_{\max}=4$, $p_{\max}=4$ at the penalty selected for that $(J,p=4)$ combination,
with the marginal variances $\mathrm{Var}(\alpha_j)$, their shares and the cumulative
shares. The fit file behind it is not shipped (about 50 MB), so this summary is the
shipped input; `code/visualization/figureS7_scree.py` plots its four shares.

```bash
python code/eval/cv_summary.py
python code/visualization/figureS7_scree.py                         # Figure S.7
```

The first command needs no external input; it also asserts that the selected model
is $J=2$, $p=2$, $\lambda=(1,10,10^4)$ and that the scree row agrees with the
$(4,4)$ CV optimum.


### `results_data/plot_cache/` — the simulation figures

The two arrays files behind Supplementary Figures 1–6, holding the estimated and
true mean, principal components, natural-parameter surface and probability
surface for the Bernoulli and Poisson cases at T = 200, m = 600, replicate 1.
The cache was rebuilt on 2026-12-19 from the RUC single-thread NLL-selected VEM
fits for seed 1: Bernoulli $\lambda=(1000,100,1000)$ and Poisson
$\lambda=(100,10,100)$. The resulting scalar metrics match the corresponding RUC final-result JSON
scalars exactly; the true arrays
are unchanged and only the estimated surfaces change. The figure scripts read
this cache and do not refit.

### What is *not* shipped

The raw per-replicate checkpoints (≈ 960 GiB) are not included, for obvious
reasons, and they are not needed: the 40 per-setting tables — one row per
replicate, 24 scalar summaries per row — already carry every quantity the
manuscript reports, and the figure arrays are shipped precomputed. A reader who
does hold the raw checkpoints can reconstruct the same tables by reading the same
24 fields from them.

---

## How to know it worked

After running Tier A you should have nineteen files in `output/figures/` and, in
`output/tables/`, three table bodies with their CSVs, the comparison files, and
fifteen per-figure data files. The verifier reports

```
[PASS] 40 per-setting tables, 4000 rows, every SHA-256 matches
[PASS] Tables 1-2: 240 numbers match the manuscript (tolerance 1e-4)  max_absdiff=4.990214e-05
[PASS] one synthetic data set runs end to end (1.3 s)  1 checkpoint(s), 1 summary file(s)
```

and exits zero. If a table script cannot find its input it names the missing path
rather than raising a bare traceback.

---

## Citing

If you use this code or data, please cite

> *Exponential-Family Principal Component Analysis of Two-Dimensional Functional
> Data with Serial Correlation*

The full citation — authors, journal, volume, pages and DOI — will be added here
once the manuscript is accepted.

## License

This repository uses two licences, because code and data are different kinds of
object:

| Material | Licence |
|:---:|:---|
| Source code (`code/`, `verify_local.py`) | **MIT** — see [LICENSE](LICENSE) |
| Data (`results_data/`, and our derived inputs in `code/data/`) | **CC BY 4.0** — https://creativecommons.org/licenses/by/4.0/ |

In short: you may reuse, modify and redistribute the code freely provided the
copyright notice is kept, and you may reuse the data freely provided this
repository is credited.

### A note on the sea-ice input

`code/data/seaice_list.npz` holds the gridded monthly binary sea-ice field that the
real-data analysis is built on: 20,210 ocean cells north of 66.5° N on the 25 km
polar-stereographic grid, 310 months from January 2001 to October 2026, with 1 for
ice and 0 for water inside the domain and NaN outside. The cube is derived from
the NOAA/NSIDC passive-microwave concentration record and is redistributed here for
convenience only; the upstream product is

> Meier, W. N., Fetterer, F., Windnagel, A. K., and Stewart, J. S. (2026).
> *NOAA/NSIDC Climate Data Record of Passive Microwave Sea Ice Concentration,
> Version 6*. National Snow and Ice Data Center.
> https://doi.org/10.7265/b18j-z797

(dataset page: https://nsidc.org/data/g02202/versions/6). Please cite that product
alongside this repository whenever the derived figures or fitted objects are
reused, and observe its own terms of use: the CC BY 4.0 licence above covers the
derived data in this repository, not the upstream product.

Following the geoscience convention, the monthly concentration fields are
dichotomized at the 15 % level (concentration ≥ 15 % is ice, < 15 % is water) to
obtain the binary ice/water indicator analysed in the manuscript.
