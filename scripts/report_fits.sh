#!/usr/bin/env bash
# The design-study fits behind paper/model.tex (the comparison table of error models, the simulated data sets, the fit with
# the Gaia scale held at HGCA's 1.37), then 29_report_figures.py, which skips the panels that need them when they are absent.
# Not part of run_all.sh: the catalogue does not depend on them. Run after run_all.sh, with the same environment variables
# (GAIA_RELEASE, CAL_WORKDIR, CAL_CONFIG_OVERRIDE, CAL_CATALOGUE_DIR, CAL_VERSION). Ten fits in parallel, then three.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; S="$REPO/scripts"; P=${PYTHON:-python3}
export GAIA_RELEASE="${GAIA_RELEASE:-dr3}"; export CAL_WORKDIR="${CAL_WORKDIR:-$REPO/runs/$GAIA_RELEASE}"; LOGS="$CAL_WORKDIR/data/logs"; mkdir -p "$LOGS"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
[ -e "$CAL_WORKDIR/data/unified_final.json" ] || { echo "no $CAL_WORKDIR/data/unified_final.json: run run_all.sh first"; exit 1; }
NAMES=(); T0=$(date +%s)
fit(){ local n=$1; shift; rm -f "$LOGS/25_$n.rc"; echo ">> 25_unified_fit.py $n $* &"; ( set +e; $P "$S/25_unified_fit.py" "$n" "$@" > "$LOGS/25_$n.log" 2>&1; echo $? > "$LOGS/25_$n.rc" ) & NAMES+=("$n"); }
wave(){ local n bad=(); wait; for n in "${NAMES[@]}"; do [ "$(cat "$LOGS/25_$n.rc" 2>/dev/null)" = 0 ] || bad+=("$n"); done; NAMES=()
  [ ${#bad[@]} = 0 ] || { echo "FAILED: ${bad[*]}   (logs: $LOGS/25_<name>.log)"; exit 1; }; echo "   wave done after $(( $(date +%s)-T0 )) s"; }
KH=kHb1,kHb2,kHb3,kHb4,kHb5; KG=kGb1,kGb2,kGb3,kGb4,kGb5
fit A_bins_legacy     legacy=1 active=kH,$KH,kG,$KG,aH      # as before: scales per G bin, isotropic floor, position and parallax independent
fit B_bins_3x3        active=kH,$KH,kG,$KG,aH               # A with the full 3x3 covariance
fit C_att             active=kH,sA,kG                       # one kH, floor per abscissa, one kG
fit H_att_kHb         active=kH,$KH,sA,kG                   # C + kH per bin
fit D_att_kGb         active=kH,sA,kG,$KG                   # C + kG per bin
fit E_att_aH_kGb      active=kH,sA,aH,kG,$KG                # D + isotropic floor
fit F_att_markers     active=kH,sA,kG markers=1             # C + mixture weights per marker class
fit G_att_kGb_markers active=kH,sA,kG,$KG markers=1         # F + kG per bin
fit J_att_markers_rv  active=kH,sA,kG markers=2             # F x RV-variability class
fit final_kG137       active=kH,sA markers=1 L=10 fixed=kG:1.37   # the adopted fit with the Gaia scale held at HGCA's value
wave
fit sim1_C    sim=1 from=C_att active=kH,sA,kG              # simulated data drawn from C and F, refitted from the default start
fit sim2_C_aH sim=2 from=C_att active=kH,sA,aH,kG
fit sim3_F    sim=3 from=F_att_markers active=kH,sA,kG markers=1
wave
$P "$S/29_report_figures.py"
