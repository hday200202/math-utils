#!/usr/bin/env bash
# Builds util-libraries with CMake. Programs land in bin/<type>/, as before.
#
# Usage:
#   ./build.sh <target> [type] [options]
#   ./build.sh help                  this message (also shown with no arguments)
#
#   target  all             the tests and llm, what 'make' used to build
#           <program>       llm, llm-testing, vision-testing, gpu-testing,
#                           image-testing, json-testing, tensor-testing,
#                           quat-testing, demo, time, random, neuralnet
#           test            build, then run every test suite
#           test-unit       the same without checkpoints: NumPy fixtures and
#                           the --unit modes
#           gpu-test        build and run gpu-testing
#           clean           delete this type's build tree and bin/<type>
#           list            print the targets
#   type    release (default), debug, or rdbi (release with debug info)
#
#   --cpu           no GPU backend, even where ROCm is installed
#   --backend B     auto (default), cpu, hip or metal
#   --arch gfxNNNN  the HIP card, when detection guesses wrong
#
#   CXXFLAGS=...    extra compiler flags, eg. CXXFLAGS=-DAI_QUANT_AVX512=0
#   HIPCC=...       hipcc somewhere the search does not look
#
# The target and type may come in either order:
#   ./build.sh llm debug        ./build.sh release test       ./build.sh
#
# Windows: run from Git Bash. It builds with MSYS2's UCRT64 GCC, CMake and
# Ninja (C:\msys64, or set MSYS2_ROOT). The HIP backend is found through
# HIP_PATH or the SDK's install folders.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PROGRAMS="llm llm-testing vision-testing gpu-testing image-testing json-testing tensor-testing quat-testing demo time random neuralnet"

say() { printf '[build] %s\n' "$*"; }
usage() { awk 'NR == 1 {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "$0"; }
die() { printf '[build] error: %s\n' "$*" >&2; exit 1; }
# a mistake in the arguments: say what, then how it should look
wrong() { printf '[build] error: %s\n\n' "$*" >&2; usage >&2; exit 2; }

[[ $# -eq 0 ]] && { usage; exit 0; }

TARGET=""; TYPE=""; BACKEND="auto"; ARCH=""
while [[ $# -gt 0 ]]; do
    arg="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
    case "$arg" in
        release|debug|rdbi)  [[ -z "$TYPE" ]] || wrong "two build types given: $TYPE and $arg"; TYPE="$arg" ;;
        --cpu)               BACKEND="cpu" ;;
        --backend)           [[ $# -ge 2 ]] || wrong "--backend needs a value"; BACKEND="$2"; shift ;;
        --arch)              [[ $# -ge 2 ]] || wrong "--arch needs a value"; ARCH="$2"; shift ;;
        -h|--help|help)      usage; exit 0 ;;
        -*)                  wrong "unknown option: $1" ;;
        *)                   [[ -z "$TARGET" ]] || wrong "two targets given: $TARGET and $1"; TARGET="$arg" ;;
    esac
    shift
done
[[ -n "$TARGET" ]] || wrong "no target given"
TYPE="${TYPE:-release}"
case "$BACKEND" in auto|cpu|hip|metal) ;; *) wrong "unknown backend: $BACKEND" ;; esac

case "$TARGET" in
    list) for p in all $PROGRAMS test test-unit gpu-test clean; do echo "$p"; done; exit 0 ;;
    all|test|test-unit|gpu-test|clean) ;;
    *) [[ " $PROGRAMS " == *" $TARGET "* ]] || wrong "unknown target: $TARGET" ;;
esac
case "$TYPE" in
    debug)   CMAKE_TYPE=Debug ;;
    rdbi)    CMAKE_TYPE=RelWithDebInfo ;;
    *)       CMAKE_TYPE=Release ;;
esac

# ---- tools ---------------------------------------------------------------
CONFIGURE_ARGS=()
EXE=""
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        EXE=".exe"
        MSYS2_ROOT="${MSYS2_ROOT:-/c/msys64}"
        MSYS2_BIN="$MSYS2_ROOT/ucrt64/bin"
        for tool in g++ cmake ninja; do
            [[ -x "$MSYS2_BIN/$tool.exe" ]] || die "no $tool in $MSYS2_BIN. In an MSYS2 UCRT64 shell: pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja"
        done
        export PATH="$MSYS2_BIN:$PATH"
        CONFIGURE_ARGS+=(-DCMAKE_CXX_COMPILER="$MSYS2_BIN/g++.exe")
        ;;
esac
command -v cmake >/dev/null 2>&1 || die "cmake is not installed"

BUILD_DIR="$ROOT_DIR/build/$TYPE"
BIN_DIR="$ROOT_DIR/bin/$TYPE"

if [[ "$TARGET" == "clean" ]]; then
    say "removing build/$TYPE and bin/$TYPE"
    rm -rf "$BUILD_DIR" "$BIN_DIR"
    exit 0
fi

# ---- configure -----------------------------------------------------------
GENERATOR="Unix Makefiles"
command -v ninja >/dev/null 2>&1 && GENERATOR="Ninja"
CONFIGURE_ARGS+=(-DAI_GPU_BACKEND="$BACKEND" -DGPU_ARCH="$ARCH" -DCMAKE_CXX_FLAGS="${CXXFLAGS:-}")
[[ -n "${HIPCC:-}" ]] && CONFIGURE_ARGS+=(-DHIPCC="$HIPCC")

# configure the first time, and again whenever any of the choices changes
STAMP="$BUILD_DIR/.build-sh-args"
WANT="$GENERATOR|$BACKEND|$ARCH|${CXXFLAGS:-}|${HIPCC:-}"
if [[ ! -f "$BUILD_DIR/CMakeCache.txt" || "$(cat "$STAMP" 2>/dev/null)" != "$WANT" ]]; then
    say "configure ($TYPE, $GENERATOR, backend $BACKEND)"
    cmake -S . -B "$BUILD_DIR" -G "$GENERATOR" -DCMAKE_BUILD_TYPE="$CMAKE_TYPE" "${CONFIGURE_ARGS[@]}"
    printf '%s' "$WANT" > "$STAMP"
fi

# ---- build ---------------------------------------------------------------
build() { say "build $* ($TYPE)"; cmake --build "$BUILD_DIR" --parallel --target "$@"; }

run() {
    local exe="$BIN_DIR/$1$EXE"; shift
    say "run ${exe#"$ROOT_DIR"/} $*"
    "$exe" "$@"
}

# NumPy for the fixtures: python3 where it has it, else the Windows launcher
pick_python() {
    if [[ -n "${PYTHON:-}" ]]; then echo "$PYTHON"; return; fi
    for py in python3 py python; do
        command -v "$py" >/dev/null 2>&1 && "$py" -c "import numpy" >/dev/null 2>&1 && { echo "$py"; return; }
    done
    die "no Python with NumPy for the fixtures (set PYTHON=...)"
}

need_gpu() {
    [[ "$(cat "$BUILD_DIR/backend.txt" 2>/dev/null)" != "cpu" ]] ||
        die "gpu-testing needs a HIP or Metal backend, and this build has none"
}

case "$TARGET" in
    all)
        build default-set ;;
    test)
        build default-set
        run quat-testing; run tensor-testing; run json-testing; run image-testing
        run llm-testing; run vision-testing ;;
    test-unit)
        build default-set
        PY="$(pick_python)"
        say "fixtures with $PY"
        "$PY" tools/make_fixtures.py
        run quat-testing; run tensor-testing; run json-testing --unit; run image-testing
        run llm-testing --unit; run vision-testing ;;
    gpu-test)
        need_gpu
        build gpu-testing
        run gpu-testing ;;
    *)
        [[ "$TARGET" == "gpu-testing" ]] && need_gpu
        build "$TARGET"
        say "done -> bin/$TYPE/$TARGET$EXE" ;;
esac
