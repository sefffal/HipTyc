#!/usr/bin/env bash
# Reproduce the calibration end to end for the configured Gaia release.
#   ./run_all.sh               run everything          ./run_all.sh --preflight    only check that the run can start
#   GAIA_RELEASE=dr3|dr4|dr2   CAL_WORKDIR=<dir with data/, figures/, paper/> (default runs/<release>)   CAL_STATIC=<static cache>
#   CAL_VERSION                version label of the catalogue, written to catalogues/<release>/<version> (default: CATALOGUE_VERSION in scripts/config.py)
#   CAL_ROUTE=flathub          pull the bright sky (G < 13.5) from FlatHUB once and match Hipparcos and Tycho-2 locally (recommended)
#   CAL_ROUTE=bulk CAL_BULK_DIR=<dir>   the same bright-sky table from bulk gaia_source files already on disk (no network)
#   CAL_CONFIG_OVERRIDE=<json> corrections to the release configuration (scripts/config.py); CAL_CATALOGUE_DIR=<dir> redirects the catalogue
#   CAL_NSS_DIR / GAIA_TAP     source of the NSS tables for the optional validation (17, 18); CAL_JOBS = parallel fits (default 16)
#   CAL_MEM_GATE=0             do not wait for free memory before each step (default: wait; the container is shared)
# Order: (1) everything the catalogue needs, each step fatal; (2) the catalogue; (3) diagnostics, comparisons, figures: a
# failure there is recorded, the remaining steps still run, and the script ends with a list and a non-zero status.
# Every step's output is kept in $CAL_WORKDIR/data/logs/<step>.log; time and peak memory go to $CAL_WORKDIR/data/timing.log.
# Inputs NOT fetched by these scripts (see README): HIP2_IAD_DIR (Hipparcos 2007 intermediate data, needed once), the Gaia
# bright sky for DR4 (CAL_BULK_DIR), and, optional, HGCA_FITS (DR3 comparison with HGCA vEDR3).
set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"; S="$REPO/scripts"; P=${PYTHON:-python3}
export GAIA_RELEASE="${GAIA_RELEASE:-dr3}"; R=$GAIA_RELEASE
export CAL_VERSION="${CAL_VERSION:-$($P -c "import sys; sys.path.insert(0,'$S'); import config; print(config.CATALOGUE_VERSION)" 2>/dev/null)}"
export CAL_WORKDIR="${CAL_WORKDIR:-$REPO/runs/$R}"; W="$CAL_WORKDIR"
[ -n "${CAL_CONFIG_OVERRIDE:-}" ] && export CAL_CONFIG_OVERRIDE="$(realpath "$CAL_CONFIG_OVERRIDE")"
[ -n "${CAL_CATALOGUE_DIR:-}" ] && { export CAL_CATALOGUE_DIR="$(realpath -m "$CAL_CATALOGUE_DIR")"; export CAL_COMPARISON_DIR="${CAL_COMPARISON_DIR:-$W/comparison}"; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
if [ "${1:-}" = --preflight ]; then exec $P "$S/preflight.py"; fi
mkdir -p "$W/data/logs"; W="$(cd "$W" && pwd)"; export CAL_WORKDIR="$W"; LOGS="$W/data/logs"; LOG="$W/data/timing.log"; JOBS=${CAL_JOBS:-16}
T0=$(date +%s); echo "== run started $(date -Is) release=$R route=${CAL_ROUTE:-tap} version=$CAL_VERSION commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)" >> "$LOG"
SOFT_FAILED=()
note(){ echo "$*"; echo "$*" >> "$LOG"; }
# Memory gate. The machine is shared: before a step starts, wait until the container has the memory that step needs
# (its measured peak plus a margin), instead of pushing the container over its limit, which kills everything in it.
# CAL_MEM_GATE=0 switches the gate off; CAL_MEM_WAIT_MIN (default 180) is how long one step may wait before the run stops.
declare -A NEED=([02f_bright]=8 [02a_candidates_local]=3 [02c_fetch_gaia]=3 [05_select_and_residuals]=5 [06_fetch_tycho2_gaia]=14 [10_tycho]=11
  [15_neighbour_inflation]=8 [15_neighbour_inflation_hipparcos]=8 [27_tycho_parallax_geometry]=8 [25_unified_fit_final]=3 [34_tycho_calibration]=16 [33_tycho_ellipse_test]=8 [30_build_catalogue]=12 [22_frame_correction]=8
  [23_design_tests]=6 [18_validation]=6 [19_paper_figures]=7 [21_sky_maps]=6 [29_report_figures]=3)      # GB; default 4; parallel fits 2 each
memfree(){ local d=/sys/fs/cgroup lim use       # GB free in this container: limit - usage + page cache (given back on demand)
  if [ -r $d/memory.max ] && [ "$(cat $d/memory.max)" != max ]; then lim=$(cat $d/memory.max); use=$(cat $d/memory.current); use=$(( use-$(awk '/^(inactive_file|active_file) /{s+=$2} END{print s+0}' $d/memory.stat) ))
  elif [ -r $d/memory/memory.limit_in_bytes ] && [ "$(cat $d/memory/memory.limit_in_bytes)" -lt 1000000000000000 ]; then lim=$(cat $d/memory/memory.limit_in_bytes); use=$(( $(cat $d/memory/memory.usage_in_bytes)-$(awk '/^total_(inactive_file|active_file) /{s+=$2} END{print s+0}' $d/memory/memory.stat) ))
  else awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo; return; fi
  echo $(( (lim-use)/1073741824 )); }
gate(){ local name=$1 need=$2 t=0 f; [ "${CAL_MEM_GATE:-1}" = 0 ] && return 0
  while f=$(memfree); [ "$f" -lt "$need" ]; do
    [ $(( t%300 )) = 0 ] && note "   waiting for memory before $name: $f GB free in this container, $need GB needed (other work holds the rest)"
    sleep 10; t=$(( t+10 ))
    [ $t -lt $(( ${CAL_MEM_WAIT_MIN:-180}*60 )) ] || { note "FATAL: $name waited ${CAL_MEM_WAIT_MIN:-180} min for $need GB of memory (CAL_MEM_GATE=0 starts regardless)"; exit 1; }
  done; }
# run NAME cmd...: one step, output to the terminal and to logs/NAME.log; returns the command's status
run(){ local name=$1; shift; gate "$name" "${NEED[$name]:-4}"; local t=$(date +%s) rc
  echo ">> [$name] $*"
  set +e; /usr/bin/time -o "$LOGS/$name.mem" -f %M "$@" 2>&1 | tee "$LOGS/$name.log"; rc=${PIPESTATUS[0]}; set -e
  printf '%6d s %7d MB  %s%s\n' $(( $(date +%s)-t )) $(( $(tail -1 "$LOGS/$name.mem" 2>/dev/null || echo 0)/1024 )) "$name" "$([ $rc = 0 ] || echo "   FAILED (status $rc)")" >> "$LOG"
  return $rc; }
step(){ run "$@" || { note "FATAL: step $1 failed; see $LOGS/$1.log"; exit 1; }; }                        # needed by the catalogue
soft(){ run "$@" || { SOFT_FAILED+=("$1"); echo "!! step $1 failed (recorded; continuing): $LOGS/$1.log"; }; }   # after the catalogue
# Parallel group: bg NAME cmd... starts a job (at most $JOBS at a time, output to logs/NAME.log); collect GROUP waits for
# all of them, logs time and memory of each, and leaves the names of the failed ones in BAD.
BG=(); TG=0; RECENT=()
bg(){ local name=$1; shift; local now x keep; [ ${#BG[@]} = 0 ] && TG=$(date +%s)
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 1; done
  # a job needs 2 GB; jobs started in the last 60 s have not allocated theirs yet, so it is set aside for them
  while now=$(date +%s); keep=(); for x in ${RECENT[@]+"${RECENT[@]}"}; do [ $(( now-x )) -lt 60 ] && keep+=("$x"); done; RECENT=(${keep[@]+"${keep[@]}"})
        [ "${CAL_MEM_GATE:-1}" != 0 ] && [ "$(memfree)" -lt $(( 2*${#RECENT[@]}+3 )) ] && [ "$(jobs -rp | wc -l)" -gt 0 ]; do sleep 5; done
  [ "$(jobs -rp | wc -l)" -gt 0 ] || gate "$name" 3; RECENT+=("$(date +%s)")
  rm -f "$LOGS/$name.rc"; echo ">> [$name] $* &"
  ( set +e; /usr/bin/time -o "$LOGS/$name.mem" -f "%e %M" "$@" > "$LOGS/$name.log" 2>&1; echo $? > "$LOGS/$name.rc" ) &
  BG+=("$name"); }
collect(){ local group=$1 name rc tm mem sum=0; BAD=(); wait
  for name in "${BG[@]}"; do rc=$(cat "$LOGS/$name.rc" 2>/dev/null || echo 99); read -r tm mem < <(tail -1 "$LOGS/$name.mem" 2>/dev/null || echo "0 0") || true
    sum=$(( sum+${mem:-0}/1024 )); [ "$rc" = 0 ] || BAD+=("$name")
    printf '%6.0f s %7d MB    %s%s\n' "${tm:-0}" $(( ${mem:-0}/1024 )) "$name" "$([ "$rc" = 0 ] || echo "   FAILED (status $rc)")" >> "$LOG"; done
  printf '%6d s %7d MB  %s (%d parallel jobs; memory = sum of their peaks)\n' $(( $(date +%s)-TG )) $sum "$group" ${#BG[@]} >> "$LOG"; BG=(); }

# ---------------- 0. can the run start? (release-day assumptions; seconds) ----------------
step preflight $P $S/preflight.py
# ---------------- 1. inputs and cross-match ----------------
step 00_cache_static $P $S/00_cache_static.py                      # release-independent inputs (no-op once cached)
step 00b_fetch_tycho1 $P $S/00b_fetch_tycho1.py                   # Tycho-1 five-parameter solutions for the leak vectors (static; no-op once cached)
step 01_fetch_hip $P $S/01_fetch_hip.py; step 03_parse_iad $P $S/03_parse_iad.py; step 04_operators $P $S/04_operators.py
if [ "${CAL_ROUTE:-}" = flathub ] || { [ "${CAL_ROUTE:-}" = bulk ] && [ -n "${CAL_BULK_DIR:-}" ]; }; then
  step 02f_bright $P $S/02f_bright_flathub.py                      # bright-sky table: no TAP rows, no cross-match tables needed
fi
step 02a_candidates_local $P $S/02a_candidates_local.py; step 02b_candidates_union $P $S/02b_candidates_union.py
step 02c_fetch_gaia $P $S/02c_fetch_gaia.py data/candidates_union.csv data/dr3_candidates.parquet
step 05_select_and_residuals $P $S/05_select_and_residuals.py
step 06_fetch_tycho2_gaia $P $S/06_fetch_tycho2_gaia.py
[ "$R" = dr3 ] && step 00_cache_ids $P $S/00_cache_static.py      # stores the DR3 id lists of this run for seeding a later release
# ---------------- 2. the calibration and the catalogue ----------------
step 10_tycho $P $S/10_tycho_dr3.py; step 15_neighbour_inflation $P $S/15_neighbour_inflation.py; step 27_tycho_parallax_geometry $P $S/27_tycho_parallax_geometry.py
step 24_accel_markers $P $S/24_accel_markers.py                    # the release's own acceleration marker and NSS origin
# One likelihood: Hipparcos kH + floor per abscissa, Gaia scale per magnitude bin and for NSS-origin rows, mixture weights per
# marker class (DR4: split by NSS origin), frame model + harmonics to degree 10.
FIT_OPTS="active=kH,sA,kG,kGb1,kGb2,kGb3,kGb4,kGb5,kGn markers=1 L=10"; [ "$R" = dr4 ] && FIT_OPTS="$FIT_OPTS nsssplit=1"
step 25_unified_fit_final $P $S/25_unified_fit.py final $FIT_OPTS
# Hipparcos proper motions, out-of-sample test. 'predicted' gives the catalogue its proper-motion frame term and 'free' its
# check values, so both must exist BEFORE 30; the other four are for the report only.
for c in "predicted fixed=kH:FIT,sA:FIT" "free active=kH,sA" "catalogue fixed=kH:1,sA:0" "free_floor active=kH,sA,aH" "bins active=kH,kHb1,kHb2,kHb3,kHb4,kHb5" "bins_floor active=kH,kHb1,kHb2,kHb3,kHb4,kHb5,aH"; do
  bg "32_hip_pm_${c%% *}" $P $S/32_hip_pm_calibration.py $c; done
collect 32_hip_pm_calibration
for n in ${BAD[@]+"${BAD[@]}"}; do case $n in 32_hip_pm_predicted|32_hip_pm_free) note "FATAL: $n failed; see $LOGS/$n.log"; exit 1;; *) SOFT_FAILED+=("$n");; esac; done
step 34_tycho_calibration $P $S/34_tycho_calibration.py final         # Tycho-2 error model (rotated ellipse, scale, additive term, companion mixture), null thresholds, spatial kernel
step 30_build_catalogue $P $S/30_build_catalogue.py final "$CAL_VERSION"
CAT="$($P -c "import sys; sys.path.insert(0,'$S'); import config; print(config.catalogue_dir('$CAL_VERSION'))")"
note "== catalogue complete after $(( $(date +%s)-T0 )) s: $CAT"
# ---------------- 3. comparisons, diagnostics, validation, figures (failures recorded, not fatal) ----------------
if [ "$R" = dr4 ]; then
  if [ -f "$($P -c "import sys; sys.path.insert(0,'$S'); import config; print(config.catalogue_dir('${CAL_COMPARE_DR3:-$CAL_VERSION}','dr3'))")/hipparcos.parquet" ]; then
    soft 31_compare_dr3_dr4 $P $S/31_compare_releases.py "dr3:${CAL_COMPARE_DR3:-$CAL_VERSION}" "$CAT"
  else note "   31_compare_dr3_dr4 skipped: no DR3 catalogue ${CAL_COMPARE_DR3:-$CAL_VERSION} (run GAIA_RELEASE=dr3 first, or set CAL_COMPARE_DR3)"; fi
fi
if [ "$R" = dr3 ]; then soft 28_compare_hgca_unified $P $S/28_compare_hgca_unified.py "$CAL_VERSION"; fi
soft 33_tycho_ellipse_test $P $S/33_tycho_ellipse_test.py      # the Gaia-independent test of the rotated Tycho-2 ellipse
soft 16_hip_pm_residuals $P $S/16_hip_pm_residuals.py
# the earlier per-magnitude-bin fits (07): tests and figures still read them
bg 07_L1_plx $P $S/07_fit_calibration.py 1 plx uw 0; bg 07_L1_const $P $S/07_fit_calibration.py 1 const uw 0
bg 07_L1_plx_kG137 $P $S/07_fit_calibration.py 1 plx uw 1.37; bg 07_L6_plx $P $S/07_fit_calibration.py 6 plx uw 0
for r in "0 6" "6 7" "7 8" "8 9" "9 10" "10 14"; do set -- $r
  bg "07_G$1-$2_joint" env JOINT=1 GMIN=$1 GMAX=$2 $P $S/07_fit_calibration.py 1 plx uw 0
  bg "07_G$1-$2_joint_pm" env JOINT=1 GMIN=$1 GMAX=$2 RESFILE=data/hip_pm_residuals.parquet TAGSFX=_pm $P $S/07_fit_calibration.py 1 plx uw 1
done
for hh in 0 1; do bg "25_unified_fit_half$hh" $P $S/25_unified_fit.py final_half$hh $FIT_OPTS holdout=$hh; done      # held-out rotation check (35)
collect 07_fit_calibration; [ ${#BAD[@]} = 0 ] || SOFT_FAILED+=("${BAD[@]}")
soft 35_rotation_checks $P $S/35_rotation_checks.py; soft 36_tgca_exports $P $S/36_tgca_exports.py "$CAL_VERSION"
soft 15_neighbour_inflation_hipparcos $P $S/15_neighbour_inflation.py hipparcos      # the part of 15 that reads the per-bin fits
soft 08_tests $P $S/08_tests.py; soft 09_diagnostics $P $S/09_diagnostics.py L1_plx_uw_kG0
soft 13_tycho_vs_hip_arbiter $P $S/13_tycho_vs_hip_arbiter.py; soft 14_tycho_blend_response $P $S/14_tycho_blend_response.py
soft 22_frame_correction $P $S/22_frame_correction.py
soft 23_design_tests $P $S/23_design_tests.py; soft 26_spatial_covariance $P $S/26_spatial_covariance.py final
if [ "$R" = dr3 ]; then soft 12_compare_hgca $P $S/12_compare_hgca.py; fi
soft 17_fetch_nss $P $S/17_fetch_nss.py; soft 18_validation $P $S/18_validation.py      # NSS: skipped unless CAL_NSS_DIR or GAIA_TAP is set
soft 29_report_figures $P $S/29_report_figures.py
soft 11_figures $P $S/11_figures.py; soft 19_paper_figures $P $S/19_paper_figures.py; soft 21_sky_maps $P $S/21_sky_maps.py; soft 20_paper_numbers $P $S/20_paper_numbers.py
# ---------------- summary ----------------
note "$(( $(date +%s)-T0 )) s  TOTAL"
SK="$(grep -h '^SKIP:' "$LOGS"/*.log 2>/dev/null | sort -u || true)"
echo; echo "== done. Catalogue: $CAT"; echo "   work folder: $W   timings and peak memory: $LOG   step logs: $LOGS/"
[ -n "$SK" ] && { echo "== skipped on purpose (inputs not configured or not applicable to this release):"; echo "$SK" | sed 's/^/   /'; echo "$SK" >> "$LOG"; }
if [ ${#SOFT_FAILED[@]} -gt 0 ]; then
  note "== THE CATALOGUE IS COMPLETE, but ${#SOFT_FAILED[@]} later step(s) FAILED: ${SOFT_FAILED[*]}"; echo "   see $LOGS/<step>.log"; exit 1
fi
note "== all steps completed"
