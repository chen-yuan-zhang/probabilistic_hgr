#!/bin/bash
# Re-run both the original and the fixed likelihood estimator on the artifacts
# of a compute_posterior.sh run and compare per-hypothesis likelihoods/rankings.
#
# usage: compare_estimators.sh <run_dir> <num_obs>
RUN_DIR="$1"
NUM_OBS="$2"
# Point OLD_BIN at a build of the pre-fix estimator to reproduce the comparison.
OLD_BIN="${OLD_BIN:-./compute_normalized_likelihood_old}"
NEW_BIN="${NEW_BIN:-./compute_normalized_likelihood}"

if [ ! -x "$OLD_BIN" ]; then
    echo "error: old estimator not found at '$OLD_BIN' (override with OLD_BIN=...)" >&2
    exit 1
fi

echo "hypothesis,old_likelihood,new_likelihood"
for iter in 01 02 03 04 05; do
    P="$RUN_DIR/iter_${iter}"
    [ -f "${P}_baseline_grounded.psas" ] || continue
    [ -f "${P}_obs.pgr.log" ] || continue
    [ -f "${P}_baseline.log" ] || continue

    HYP=$(./posterior_helper extract "${P}_obs.pgr.log" 2>/dev/null)

    OLD_OUT=$("$OLD_BIN" "${P}_baseline_grounded.psas" "${P}_obs.pgr.log" "${P}_baseline.log" 1.0 "$NUM_OBS" 1 0.9 2>/dev/null)
    OLD_LIK=$(echo "$OLD_OUT" | grep -A 1 "Normalized Likelihood:" | grep "P̂" | head -1 | sed 's/.*= //')

    NEW_OUT=$("$NEW_BIN" "${P}_baseline_grounded.psas" "${P}_obs.pgr.log" "${P}_baseline.log" 1.0 "$NUM_OBS" 1 0.9 2>"${P}_new_warnings.txt")
    NEW_LIK=$(echo "$NEW_OUT" | grep "^LIKELIHOOD_RESULT" | awk '{print $2}')

    echo "${HYP},${OLD_LIK:-FAILED},${NEW_LIK:-FAILED}"
done
