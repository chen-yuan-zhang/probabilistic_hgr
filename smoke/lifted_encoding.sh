#!/bin/bash
# Smoke test of lifted_encoding/hddl_pgr.py, the observation-enforcing compilation
# written in HDDL, with the PANDA binaries shipped in the repository root:
#   1. encode the first 5 observed actions of kitchen-100 p-0003, for partial (pgrpo)
#      and full (pgrfo) observability;
#   2. solve the encoded problem with pplanner and convert its plan (pandaPIparser -c);
#   3. verify that plan on the encoded files, decode it, and verify the decoded plan on
#      the original files;
#   4. check that the observations are in the decoded plan, in order (pgrpo) or as its
#      first actions (pgrfo);
#   5. encode an observation the goal cannot produce: pplanner must prove the problem
#      unsolvable.
#
# usage: smoke/lifted_encoding.sh      (from anywhere; TOOLS=dir to use binaries elsewhere)
set -u
cd "$(dirname "$0")/.."
TOOLS="${TOOLS:-.}"
for tool in pandaPIparser pandaPIgrounder pplanner; do
    if [ ! -x "$TOOLS/$tool" ]; then
        echo "error: $TOOLS/$tool is missing or not executable (chmod +x it, or set TOOLS=dir)" >&2
        exit 1
    fi
done
B=benchmarks/kitchen-100
DOMAIN=$B/00-domain/domain_explicit_hypotheses.hddl
PROBLEM=$B/01-problems/p-0003-kitchen.hddl
OBS=$B/02-solutions/p-0003-kitchen.txt
ENCODE="python3 lifted_encoding/hddl_pgr.py"
WORK=$(mktemp -d)
fail=0

verify() {
    "$TOOLS/pandaPIparser" -v "$@" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -q "Plan verification result: true"
}

solve() {  # solve DIR: parse, ground and plan DIR/domain.hddl DIR/problem.hddl
    "$TOOLS/pandaPIparser" "$1/domain.hddl" "$1/problem.hddl" "$1/task.htn" > "$1/parse.log" 2>&1 &&
        "$TOOLS/pandaPIgrounder" -q "$1/task.htn" "$1/task.psas" > "$1/ground.log" 2>&1 &&
        "$TOOLS/pplanner" -t 120 "$1/task.psas" > "$1/planner.log" 2>&1
    grep -a -o "Status: [A-Za-z ]*" "$1/planner.log" | head -1
}

for mode in pgrpo pgrfo; do
    D=$WORK/$mode
    mkdir -p "$D"
    $ENCODE encode $DOMAIN $PROBLEM $OBS "$D/domain.hddl" "$D/problem.hddl" --num-obs 5 --mode $mode > /dev/null
    status=$(solve "$D")
    "$TOOLS/pandaPIparser" -c "$D/planner.log" "$D/plan.txt" > /dev/null 2>&1
    if $ENCODE decode "$D/plan.txt" "$D/decoded.txt" > /dev/null 2>&1 &&
        verify "$D/domain.hddl" "$D/problem.hddl" "$D/plan.txt" &&
        verify $DOMAIN $PROBLEM "$D/decoded.txt" &&
        $ENCODE check "$D/decoded.txt" $OBS --num-obs 5 --mode $mode > "$D/check.txt"; then
        echo "ok    $mode: $status; $(cat "$D/check.txt")"
    else
        echo "FAIL  $mode: $status (files in $D)"
        fail=1
    fi
done

D=$WORK/impossible
mkdir -p "$D"
printf '(add oil pan1)(add milk pot2)\n' > "$D/observations.txt"
$ENCODE encode $DOMAIN $PROBLEM "$D/observations.txt" "$D/domain.hddl" "$D/problem.hddl" > /dev/null
status=$(solve "$D")
if [[ "$status" == *Proven* ]]; then
    echo "ok    an observation the goal cannot produce: $status"
else
    echo "FAIL  an observation the goal cannot produce: $status (files in $D)"
    fail=1
fi

[ $fail -eq 0 ] && rm -rf "$WORK"
exit $fail
