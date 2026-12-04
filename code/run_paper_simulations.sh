#!/bin/bash
# =============================================================================
# sEFPC paper simulations - full automation driver (private server version)
# =============================================================================
# Loops over every parameter combination of the paper's Section "Simulation
# Studies", running them back to back on a single server, with resume support
# (each seed has its own checkpoint, so re-running this script after an
# interruption continues from where it stopped).
#
# Coverage matrix: FAMILIES x N_TIMES x NTS x {VEM, LEM} x N_SIMU seeds
#   Pass 1 - VEM: full 5-fold CV per seed to select the penalty (paper exact)
#   Pass 2 - LEM: the penalty is inherited seed by seed from the same VEM
#                 combination's CV result (paper: "LEM penalty = VEM value")
#
# Note: the full run (40 combinations x 100 seeds) is a month-scale amount of
# compute on 64 cores; after an interruption just re-run the script to resume.
#
# Usage:
#   bash run_paper_simulations.sh                     # full run (default 64 cores, 40 combinations)
#   N_SIMU=2 NTS="200" N_TIMES="200" PARALLEL_COMBOS=2 \
#       TOTAL_CORES=8 bash run_paper_simulations.sh   # small pilot
#
# ---- running in the background (nohup + setsid own process group; recommended on a server) ----
#   mkdir -p logs                    # the redirection directory must already exist, otherwise
#                                    # the command fails at once (the most common "instant exit")
#   setsid nohup bash run_paper_simulations.sh > logs/run_paper.out 2>&1 &
#   echo $! > logs/run_paper.pid            # record the PID (after setsid PID == process group ID)
#   tail -f logs/run_paper.out              # follow the total output (per-combination detail lives in
#                                           # results_data/simulation_run/driver_logs/)
#   Note: the terminal instantly reporting "[1]+ Done" right after start is normal - setsid
#   has to fork, the parent exits immediately, and the script plus python have moved to an
#   independent session and keep running; it does not mean the job finished!
#   Check the real state (do not start a second copy just because of the [1] message):
#     ps aux | grep -E "main_simu|run_paper"    # processes present = the job is running
#     tail -f logs/run_paper.out                # output keeps coming = the job is running
#   The script takes its own flock anti-double-start lock: a second start is refused
#   (exit 1 with a FATAL message).
#
# ---- Troubleshooting guide (when a run exits instantly or ends early, check in this order) ----
#   1. logs/run_paper_*.out              total output: preflight errors and the tail of every
#                                        failed combination's log are written here
#   2. results_data/simulation_run/driver_logs/<combination>.log  that combination's full python
#                                        output (tracebacks such as ImportError)
#   3. results_data/simulation_run/driver_logs/<combination>.exit  the exit code of that
#                                        combination's most recent run
#   4. the "final status" table printed at the end: DONE/INCOMPLETE plus the exit code per
#      combination
#   Every seed has its own checkpoint, so re-running the same command after any interruption
#   or failure resumes the run.
#
# ---- Stopping the whole simulation (driver plus all parallel python children) ----
#   kill -- -$(cat run_paper.pid)      # preferred: terminate the whole process group
#                                      # (negative PID = process group)
#   # if the PID file is lost or the group has scattered, fall back to the process names:
#   pkill -f 'run_paper_simulations.sh'; pkill -f 'main_simu.py'
#   Interrupting is safe: every seed has its own checkpoint, re-running resumes the run.
#
# ---- Running in batches (any subset of environment variables + resume, all via nohup) ----
#   Run this once before the first batch: mkdir -p logs
#   (a missing redirection directory makes the command fail at once)
#   Give every batch its own output/pid file name so they do not overwrite each other:
#   batch 1: all VEM first (to obtain the CV penalties):
#     PASSES="VEM" setsid nohup bash run_paper_simulations.sh > logs/run_paper_VEM.out 2>&1 &
#     echo $! > logs/run_paper_VEM.pid
#   batch 2: then all LEM (inheriting batch 1's VEM):
#     PASSES="LEM" setsid nohup bash run_paper_simulations.sh > logs/run_paper_LEM.out 2>&1 &
#     echo $! > logs/run_paper_LEM.pid
#   bernoulli family only:
#     FAMILIES="bernoulli" setsid nohup bash run_paper_simulations.sh > logs/run_paper_ber.out 2>&1 &
#   T=200 combinations only:
#     N_TIMES="200" setsid nohup bash run_paper_simulations.sh > logs/run_paper_T200.out 2>&1 &
#   large nt combinations only:
#     NTS="400 500 600" setsid nohup bash run_paper_simulations.sh > logs/run_paper_ntbig.out 2>&1 &
#   stop the corresponding batch: kill -- -$(cat run_paper_VEM.pid) and so on
#   (match the file name)
#
# Common environment variables (all have defaults):
#   FAMILIES  N_TIMES  NTS  N_SIMU  SEED_START  MAX_ITER
#   PASSES  TOTAL_CORES  PARALLEL_COMBOS  RESULTS_BASE  CONDA_ENV  PYTHON  DIST_ROOT
# =============================================================================

# ---------------------------- configurable items (environment variables) ----------------------------
FAMILIES="${FAMILIES:-bernoulli poisson}"     # exponential family
N_TIMES="${N_TIMES:-200 500}"                  # time length T
NTS="${NTS:-200 300 400 500 600}"              # spatial observations per time point m (nt)
N_SIMU="${N_SIMU:-100}"                        # simulation replicates per combination (seeds)
SEED_START="${SEED_START:-1}"                  # first seed
MAX_ITER="${MAX_ITER:-100}"                    # EM maximum iterations (default 100)
PASSES="${PASSES:-VEM LEM}"                    # batches to run: "VEM" / "LEM" / "VEM LEM" (space separated)
TOTAL_CORES="${TOTAL_CORES:-256}"              # total server cores (A6: 256, actually TOTAL-PARALLEL are used)
PARALLEL_COMBOS="${PARALLEL_COMBOS:-16}"       # task pool size (combinations running at the same time)
RESULTS_BASE="${RESULTS_BASE:-results_data/simulation_run}"  # results root (relative to DIST_ROOT)
CONDA_ENV="${CONDA_ENV-sefpc}"                 # conda env name; use - not :- so that CONDA_ENV="" skips activation
PYTHON="${PYTHON:-python}"                     # Python interpreter (after conda activation this is the env's python)

# ---------------------------- dynamic CPU task pool ----------------------------
# Scheduling model: wait -n token bucket = a combination-level dynamic task pool.
#   At any moment at most PARALLEL_COMBOS combinations run, each owning
#   CORES_PER_COMBO cores (joblib parallelises that combination's 100 seeds inside).
#   When a combination finishes -> wait -n returns at once -> the next queued
#   combination takes its place immediately and the freed cores are reused with no
#   idle fixed slot.
# Core budget: PARALLEL_COMBOS x CORES_PER_COMBO = actual occupancy,
#   e.g. 16x15=240 cores (16 of the 256 left for the system/IO/ssh).
CORES_PER_COMBO=$(( TOTAL_CORES / PARALLEL_COMBOS - 1 ))
[ "$CORES_PER_COMBO" -lt 1 ] && CORES_PER_COMBO=1

set -u

# bash >= 4.3 (needed for the wait -n token bucket concurrency)
if [ "${BASH_VERSINFO[0]:-0}" -lt 4 ] || \
   { [ "${BASH_VERSINFO[0]:-0}" -eq 4 ] && [ "${BASH_VERSINFO[1]:-0}" -lt 3 ]; }; then
    echo "bash >= 4.3 is required (for wait -n), current ${BASH_VERSION:-?}" >&2
    exit 1
fi

# ---------------------------- locate the script directory ----------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# ---------------------------- resolve the results root ----------------------------
# RESULTS_BASE defaults to a path relative to DIST_ROOT (that is code_dist,
# the parent of the code/ directory holding this script), with the same convention as
# paths.RUN_ROOT on the Python side (paths.py: RUN_ROOT = DIST_ROOT/results_data/simulation_run).
# The script cds into its own directory (code/) before running main_simu.py; without this
# resolution step "results_data/simulation_run" would end up inside code/.
# Relative paths are therefore always joined onto DIST_ROOT, absolute paths are used as is.
# To write the results outside the package, override it directly, for example:
#   RESULTS_BASE=/data/sefpc/runs/paper bash run_paper_simulations.sh
# To swap the whole dist root, override DIST_ROOT (default = SCRIPT_DIR/..):
#   DIST_ROOT=/data/pkgs/sefpc_dist bash run_paper_simulations.sh
DIST_ROOT="${DIST_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
case "$RESULTS_BASE" in
    /*) ;;                                              # absolute path: use as is
    *)  RESULTS_BASE="$DIST_ROOT/$RESULTS_BASE" ;;      # relative path: relative to the dist root
esac

# ---------------------------- conda environment activation ----------------------------
# Private server conda environment (default sefpc). Skipped when already inside it; when
# conda is available, source conda.sh + activate; otherwise probe the usual install
# locations; if everything fails fall back to $PYTHON (which must be executable in PATH).
if [ -n "$CONDA_ENV" ]; then
    if [ "${CONDA_DEFAULT_ENV:-}" = "$CONDA_ENV" ]; then
        echo "[conda] already in environment $CONDA_ENV"
    else
        CONDA_BASE="$(conda info --base 2>/dev/null || true)"
        if [ -z "${CONDA_BASE:-}" ]; then
            for cand in "$HOME/miniconda3" "$HOME/anaconda3" "/opt/miniconda3" "/opt/conda"; do
                [ -f "$cand/etc/profile.d/conda.sh" ] && { CONDA_BASE="$cand"; break; }
            done
        fi
        if [ -n "${CONDA_BASE:-}" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
            # shellcheck disable=SC1091
            source "$CONDA_BASE/etc/profile.d/conda.sh"
            conda activate "$CONDA_ENV"
            echo "[conda] activated $CONDA_ENV -> $(command -v python)"
        fi
        if [ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]; then
            echo "[warn] conda environment '$CONDA_ENV' is not ready (not found or activation failed), falling back to PYTHON=$PYTHON" >&2
        fi
    fi
fi

# ---------------------------- startup self-check (preflight) ----------------------------
# Quickly verify the python environment and that the code loads before submitting any
# combination. Otherwise a missing dependency makes all 40 combinations exit instantly
# (each with exit=1), the script finishes in seconds and the cause is hard to find.
if ! "$PYTHON" -c "import numpy, scipy, pandas, joblib, tqdm" >/dev/null 2>&1; then
    echo "[FATAL] $PYTHON is missing core dependencies (numpy/scipy/pandas/joblib/tqdm), details:" >&2
    "$PYTHON" -c "import numpy, scipy, pandas, joblib, tqdm"
    echo "[FATAL] fix: conda activate ${CONDA_ENV:-<env>} then pip install -r requirements.txt" >&2
    exit 1
fi
if ! "$PYTHON" main_simu.py --help >/dev/null 2>&1; then
    echo "[FATAL] main_simu.py cannot be loaded (module import error or broken code), details:" >&2
    "$PYTHON" main_simu.py --help
    exit 1
fi
echo "[preflight] OK: $("$PYTHON" -c 'import sys, numpy; print("python " + sys.version.split()[0] + ", numpy " + numpy.__version__)')"

DRIVER_LOG_DIR="$RESULTS_BASE/driver_logs"
mkdir -p "$DRIVER_LOG_DIR"

# ---------------------------- anti-double-start lock ----------------------------
# Only one driver instance per RESULTS_BASE: several instances would write the same
# checkpoint files concurrently, possibly corrupting seed_*.npz (this happened before:
# 3 batches were started twice).
# The kernel releases flock automatically when the process exits (including kill -9),
# so a stale lock never needs cleaning up.
if command -v flock >/dev/null 2>&1; then
    exec 9>"$DRIVER_LOG_DIR/driver.lock"
    if ! flock -n 9; then
        echo "[FATAL] a driver is already running for the same RESULTS_BASE ($RESULTS_BASE)," >&2
        echo "        to avoid several processes corrupting checkpoints concurrently, this start is refused." >&2
        echo "        Confirm the old job has ended (ps aux | grep run_paper) before starting again." >&2
        exit 1
    fi
else
    echo "[warn] flock not found, skipping the anti-double-start lock (do not run this script concurrently by hand)"
fi

# ---------------------------- helper functions ----------------------------
# Check whether all N_SIMU seeds of a combination are complete (basis for resume)
combo_done() {
    local family=$1 method=$2 n_time=$3 nt=$4
    local ckpt_dir="$RESULTS_BASE/checkpoints/${family}_${method}/T${n_time}_nt${nt}"
    local seed f
    for ((s = SEED_START; s < SEED_START + N_SIMU; s++)); do
        f="$(printf '%s/seed_%04d.npz' "$ckpt_dir" "$s")"
        [ -f "$f" ] || return 1
    done
    return 0
}

# Run one combination (called in the background; python output goes to its own log)
# The exit code is written to <tag>.exit for the final status summary; on failure the
# log tail is printed to the total output so the cause is visible at once.
run_one_combo() {
    local family=$1 method=$2 n_time=$3 nt=$4
    local tag="${family}-${method}-T${n_time}-nt${nt}"
    local log="$DRIVER_LOG_DIR/${tag}.log"
    local extra_args=()
    local t0 t1 rc n_ckpt ckpt_dir

    if [ "$method" = "LEM" ]; then
        # LEM penalty inheritance: read the same combination's VEM CV penalty seed by seed
        extra_args=(--inherit-lambda-family "$family" --inherit-lambda-method VEM --skip-cv)
    fi

    t0=$(date +%s)
    echo "[$(date '+%F %T')] === start $tag (cores=$CORES_PER_COMBO) ===" | tee -a "$log"
    "$PYTHON" main_simu.py \
        --family "$family" \
        --method "$method" \
        --n-time "$n_time" \
        --nt "$nt" \
        --n-simu "$N_SIMU" \
        --seed-start "$SEED_START" \
        --max-iter "$MAX_ITER" \
        --n-cores "$CORES_PER_COMBO" \
        --results-dir "$RESULTS_BASE" \
        "${extra_args[@]}" >> "$log" 2>&1
    rc=$?
    t1=$(date +%s)
    echo "[$(date '+%F %T')] === end $tag (exit=$rc, elapsed=$((t1 - t0))s) ===" | tee -a "$log"
    echo "$rc" > "$DRIVER_LOG_DIR/${tag}.exit"

    # number of checkpoints on disk (all-skip also gives exit=0, but then the count is full)
    ckpt_dir="$RESULTS_BASE/checkpoints/${family}_${method}/T${n_time}_nt${nt}"
    n_ckpt=$(ls "$ckpt_dir"/seed_*.npz 2>/dev/null | wc -l)

    if [ "$rc" -ne 0 ]; then
        # failure: print the log tail to the total output (also goes to run_paper_*.out under
        # nohup), so the cause is visible without opening any file
        echo "[FAIL] $tag (exit=$rc, elapsed=$((t1 - t0))s), log tail:" | tee -a "$log"
        tail -n 30 "$log"
        echo "[FAIL] $tag full log: $log"
    elif [ "$n_ckpt" -lt "$N_SIMU" ]; then
        # exit=0 but the checkpoints are not full: python exited early (instant exit or a
        # wrong "already done" decision) without running all seeds.
        # Note: a small pilot that legitimately completes in seconds with full checkpoints
        # does not trigger this warning.
        echo "[WARN] $tag exit=0 but checkpoints only $n_ckpt/$N_SIMU "
              "(elapsed=$((t1 - t0))s) - python exited early, not all seeds ran" | tee -a "$log"
    fi
    return $rc
}

# ---------------------------- combination matrix ----------------------------
t_total0=$(date +%s)

declare -a GRID
for family in $FAMILIES; do
    for n_time in $N_TIMES; do
        for nt in $NTS; do
            GRID+=("$family:$n_time:$nt")
        done
    done
done

# LPT scheduling (Longest Processing Time first): submit by descending estimated cost.
# A single combination costs about T x nt (the CV work per combination is proportional to
# the number of observations), so slow combinations (T500 with a large nt) start first and
# fast ones fill the gaps in the task pool afterwards - this minimises the idle tail while
# the last combinations finish.
# (The submission order only affects scheduling, never results; each combination computes
# independently of the others.)
GRID=($(printf '%s\n' "${GRID[@]}" | sort -t: -k2,2nr -k3,3nr))

N_COMBOS=${#GRID[@]}
N_RUNS=$(( N_COMBOS * 2 ))
echo "============================================================"
echo "sEFPC paper simulations - full automation"
echo "  families: $FAMILIES"
echo "  T:        $N_TIMES"
echo "  nt:       $NTS"
echo "  seeds:    $SEED_START..$((SEED_START + N_SIMU - 1))  ($N_SIMU per combination)"
echo "  EM iter:  $MAX_ITER"
echo "  combos:   $N_COMBOS (x2 passes = $N_RUNS tasks)"
echo "  parallel: $PARALLEL_COMBOS combinations at a time, $CORES_PER_COMBO cores each"
echo "  results:  $RESULTS_BASE"
echo "  conda:    ${CONDA_ENV:-<none>}  (PYTHON=$PYTHON)"
echo "============================================================"

# ---------------------------- Pass 1: VEM (full CV) ----------------------------
if [[ " $PASSES " == *" VEM "* ]]; then
    echo ""
    echo "############ Pass 1: VEM (full 5-fold CV per seed) ############"
    p1_failed=0
    running=0
    for entry in "${GRID[@]}"; do
        family="${entry%%:*}"
        rest="${entry#*:}"
        n_time="${rest%%:*}"
        nt="${rest##*:}"
        method="VEM"

        if combo_done "$family" "$method" "$n_time" "$nt"; then
            echo "[skip] $family-$method-T${n_time}-nt${nt}: $N_SIMU seeds already complete"
            continue
        fi
        echo "[submit] $family-$method-T${n_time}-nt${nt}"
        run_one_combo "$family" "$method" "$n_time" "$nt" &
        running=$((running + 1))
        if [ "$running" -ge "$PARALLEL_COMBOS" ]; then
            wait -n || p1_failed=$((p1_failed + 1))
            running=$((running - 1))
        fi
    done
    wait || p1_failed=$((p1_failed + 1))
    echo "## Pass 1 done: failed/abnormal exits about $p1_failed (re-running the script resumes) ##"
else
    echo "[skip-pass] PASSES does not contain VEM, skipping Pass 1"
fi

# ---------------------------- Pass 2: LEM (inherits the VEM penalty) ----------------------------
if [[ " $PASSES " == *" LEM "* ]]; then
    echo ""
    echo "############ Pass 2: LEM (penalty inherited from VEM seed by seed) ############"
    p2_failed=0
    running=0
    for entry in "${GRID[@]}"; do
        family="${entry%%:*}"
        rest="${entry#*:}"
        n_time="${rest%%:*}"
        nt="${rest##*:}"
        method="LEM"

        if combo_done "$family" "$method" "$n_time" "$nt"; then
            echo "[skip] $family-$method-T${n_time}-nt${nt}: $N_SIMU seeds already complete"
            continue
        fi
        if ! combo_done "$family" "VEM" "$n_time" "$nt"; then
            echo "[warn] $family-LEM-T${n_time}-nt${nt}: the source VEM run is not complete yet, missing seeds will fail at run time"
        fi
        echo "[submit] $family-$method-T${n_time}-nt${nt}"
        run_one_combo "$family" "$method" "$n_time" "$nt" &
        running=$((running + 1))
        if [ "$running" -ge "$PARALLEL_COMBOS" ]; then
            wait -n || p2_failed=$((p2_failed + 1))
            running=$((running - 1))
        fi
    done
    wait || p2_failed=$((p2_failed + 1))
    echo "## Pass 2 done: failed/abnormal exits about $p2_failed (re-running the script resumes) ##"
else
    echo "[skip-pass] PASSES does not contain LEM, skipping Pass 2"
fi

# ---------------------------- final status ----------------------------
echo ""
echo "============================================================"
echo "Final status:"
all_done=0
fail_seen=0
for entry in "${GRID[@]}"; do
    family="${entry%%:*}"
    rest="${entry#*:}"
    n_time="${rest%%:*}"
    nt="${rest##*:}"
    for method in VEM LEM; do
        tag="${family}-${method}-T${n_time}-nt${nt}"
        st_rc=""
        if [ -f "$DRIVER_LOG_DIR/${tag}.exit" ]; then
            st_rc="exit=$(cat "$DRIVER_LOG_DIR/${tag}.exit" 2>/dev/null || echo '?')"
            [ "$st_rc" != "exit=0" ] && fail_seen=1
        fi
        if combo_done "$family" "$method" "$n_time" "$nt"; then
            st="DONE"
        else
            st="INCOMPLETE"
            all_done=1
        fi
        printf "  %-9s %-4s T%-4s nt%-4s  %-11s %s\n" "$family" "$method" "$n_time" "$nt" "$st" "$st_rc"
    done
done
echo "============================================================"
echo "Total elapsed this run: $(( $(date +%s) - t_total0 ))s"
if [ "$fail_seen" -ne 0 ]; then
    echo "Some combinations exited with exit!=0 (see the exit column above); full log per combination: $DRIVER_LOG_DIR/<combination>.log"
fi
if [ "$all_done" -eq 0 ]; then
    # a large job (>=1000 runs) completing within 1 minute looks like a checkpoint
    # misjudgement (a small pilot finishing in seconds legitimately does not trigger this)
    if [ $(( $(date +%s) - t_total0 )) -lt 60 ] && [ $((N_COMBOS * N_SIMU)) -ge 1000 ]; then
        echo "[WARN] all DONE but total elapsed < 60s - if this is the first full run, a checkpoint misjudgement is likely"
        echo "       (does RESULTS_BASE point at an already finished old directory? or does SEED_START overlap existing files?)"
    fi
    echo "All complete!"
else
    echo "Some combinations are INCOMPLETE; re-running this script resumes them; failure logs are in $DRIVER_LOG_DIR/"
fi
exit $all_done
