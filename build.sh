#!/bin/bash
# Build the estimators in this repository.
#
# There is no CMakeLists.txt here (see README, "Building"), so these are
# compiled directly. Verified with g++ 11.4 / C++17 on Ubuntu 22.04 x86-64.
#
# This does NOT build the PANDA toolchain — pandaPIparser, pandaPIgrounder,
# pplanner and pandaPIpgrRepairVerify are prebuilt binaries shipped in the
# repository root.

set -e

CXX="${CXX:-g++}"
CXXFLAGS="${CXXFLAGS:--O2 -std=c++17 -I.}"

# Shared HTN model and utility sources.
SHARED="htnModel/Model.cpp htnModel/ProgressionNetwork.cpp utils/FlexIntStack.cpp utils/IntUtil.cpp utils/StringUtil.cpp utils/noDelIntSet.cpp"

echo "==> compute_normalized_likelihood (three-stage estimator)"
$CXX $CXXFLAGS -o compute_normalized_likelihood compute_normalized_likelihood.cpp $SHARED

echo "==> compute_monroe (Monroe driver)"
$CXX $CXXFLAGS -o compute_monroe compute_monroe.cpp $SHARED

echo "==> posterior_helper (log parsing / hypothesis extraction)"
$CXX $CXXFLAGS -o posterior_helper posterior_helper.cpp $SHARED

echo "==> compute_posterior (likelihood normalization)"
$CXX $CXXFLAGS -o compute_posterior compute_posterior.cpp

echo
echo "Done. Built: compute_normalized_likelihood compute_monroe posterior_helper compute_posterior"
