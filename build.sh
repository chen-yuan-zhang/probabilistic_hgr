#!/bin/bash
#
# One-step build. Configures CMake, builds every target, and copies the
# binaries into the repository root, which is where the pipeline scripts
# look for them.
#
#   ./build.sh              build everything and install into the repo root
#   ./build.sh --clean      wipe the build directory first
#   ./build.sh -j 8         set the parallelism (default: all cores)
#   ./build.sh --debug      build with CMAKE_BUILD_TYPE=Debug
#
# Environment: BUILD_DIR (default "build"), CXX, CMAKE_BUILD_TYPE.
#
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

BUILD_DIR="${BUILD_DIR:-build}"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
JOBS=""
CLEAN=0

while [ $# -gt 0 ]; do
    case "$1" in
        --clean)  CLEAN=1; shift ;;
        --debug)  BUILD_TYPE=Debug; shift ;;
        -j)       JOBS="$2"; shift 2 ;;
        -j*)      JOBS="${1#-j}"; shift ;;
        -h|--help)
            sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *)
            echo "unknown option: $1 (try --help)" >&2
            exit 1 ;;
    esac
done

if ! command -v cmake > /dev/null 2>&1; then
    echo "error: cmake not found. Install cmake (>= 3.16), or compile manually;" >&2
    echo "       see the Building section of README.md." >&2
    exit 1
fi

if [ -z "$JOBS" ]; then
    JOBS="$( { command -v nproc > /dev/null 2>&1 && nproc; } || echo 4 )"
fi

if [ "$CLEAN" -eq 1 ]; then
    echo "==> removing $BUILD_DIR"
    rm -rf "$BUILD_DIR"
fi

echo "==> configuring ($BUILD_TYPE)"
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$BUILD_TYPE"

echo "==> building with $JOBS job(s)"
cmake --build "$BUILD_DIR" -j "$JOBS"

# The scripts invoke ./<binary> from the repository root, so install them there.
BINARIES="compute_normalized_likelihood compute_monroe posterior_helper compute_posterior pandaPIpgrRepairVerify"

echo "==> installing into repository root"
encoder_changed=0
for b in $BINARIES; do
    src="$BUILD_DIR/$b"
    if [ ! -f "$src" ]; then
        echo "    WARNING: $b was not built" >&2
        continue
    fi
    if [ "$b" = "pandaPIpgrRepairVerify" ] && [ -f "$b" ] && ! cmp -s "$src" "$b"; then
        encoder_changed=1
    fi
    cp -f "$src" "$b"
    chmod +x "$b"
    echo "    $b"
done

echo
echo "Done. Run the pipeline with ./compute_posterior.sh (see README.md)."

if [ "$encoder_changed" -eq 1 ]; then
    echo
    echo "Note: pandaPIpgrRepairVerify is tracked in git and has just been replaced"
    echo "      by your local build, so it will show as modified. That is expected."
    echo "      Discard it with: git checkout -- pandaPIpgrRepairVerify"
fi
