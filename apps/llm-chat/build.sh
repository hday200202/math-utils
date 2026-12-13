#!/usr/bin/env bash
# Builds llm-chat, the local model chat window.
#
#   - clones UILO into ext/UILO (once), and has it fetch its own dependencies:
#     SDL3, VALO and the Vulkan SDK
#   - configures and builds with CMake under build/<Mode>; the program lands in bin/
#
# Usage:
#   ./build.sh            # Release
#   ./build.sh debug      # Debug
#   ./build.sh clean      # start this configuration over (leaves ext/ alone)
#   ./build.sh run        # build, then start it
#   ./build.sh update     # also pull the latest UILO and refresh its dependencies
#
# Windows: run from Git Bash. It builds with MSYS2's UCRT64 GCC, CMake and Ninja
# (C:\msys64, or set MSYS2_ROOT), because the inference engine needs GCC.
# macOS: Xcode's command-line tools and CMake (brew install cmake ninja).
# Linux: a C++26 compiler (g++ 14+ or clang 18+), CMake, and the X11/Wayland
# development packages SDL3 needs, eg. on Debian/Ubuntu:
#   sudo apt install build-essential cmake ninja-build libx11-dev libxext-dev \
#     libxrandr-dev libxi-dev libxcursor-dev libxfixes-dev libwayland-dev \
#     libxkbcommon-dev libgl-dev
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

UILO_REPO="https://github.com/hday200202/UILO.git"
VALO_REPO="https://github.com/hday200202/VALO.git"

MODE="Release"; DO_CLEAN=0; DO_RUN=0; DO_UPDATE=0
for arg in "$@"; do
    case "$(printf '%s' "$arg" | tr '[:upper:]' '[:lower:]')" in
        debug)   MODE="Debug" ;;
        release) MODE="Release" ;;
        clean)   DO_CLEAN=1 ;;
        run)     DO_RUN=1 ;;
        update)  DO_UPDATE=1 ;;
        -h|--help) awk 'NR == 1 {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "$0"; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

say() { printf '[llm-chat] %s\n' "$*"; }
die() { printf '[llm-chat] error: %s\n' "$*" >&2; exit 1; }

# ---- tools ---------------------------------------------------------------
WINDOWS=0
CONFIGURE_ARGS=()
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        WINDOWS=1
        MSYS2_ROOT="${MSYS2_ROOT:-/c/msys64}"
        MSYS2_BIN="$MSYS2_ROOT/ucrt64/bin"
        for tool in g++ gcc cmake ninja; do
            [[ -x "$MSYS2_BIN/$tool.exe" ]] || die "no $tool in $MSYS2_BIN. Install MSYS2 (winget install -e --id MSYS2.MSYS2), then in its UCRT64 shell: pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja"
        done
        # MSYS2's own tools first, so its cmake and ninja are the ones found
        export PATH="$MSYS2_BIN:$PATH"
        CONFIGURE_ARGS+=(-DCMAKE_C_COMPILER="$MSYS2_BIN/gcc.exe" -DCMAKE_CXX_COMPILER="$MSYS2_BIN/g++.exe")
        ;;
esac
for tool in git cmake; do
    command -v "$tool" >/dev/null 2>&1 || die "$tool is not installed"
done

# ---- UILO ----------------------------------------------------------------
if [[ ! -e ext/UILO/.git ]]; then
    say "fetching UILO"
    git clone --filter=blob:none --single-branch --branch main "$UILO_REPO" ext/UILO
elif [[ $DO_UPDATE -eq 1 ]]; then
    say "pulling UILO"
    # CMake re-applies the build patch at configure time; take it off so the pull is clean
    git -C ext/UILO apply --reverse --check ../uilo-build.patch 2>/dev/null && git -C ext/UILO apply --reverse ../uilo-build.patch
    git -C ext/UILO pull --ff-only
fi

VALO_EXT=ext/UILO/ext/VALO/ext
if [[ $DO_UPDATE -eq 0 && -e ext/UILO/ext/VALO/.git && -f $VALO_EXT/SDL3/CMakeLists.txt && -f $VALO_EXT/stb/stb_image.h ]]; then
    say "UILO's dependencies are present"
else
    say "fetching UILO's dependencies (the first time takes a while)"
    if [[ ! -e ext/UILO/ext/VALO/.git ]]; then
        git clone --filter=blob:none --single-branch --branch main --no-checkout "$VALO_REPO" ext/UILO/ext/VALO
        printf '%s\n' '/*' '!/examples/' | git -C ext/UILO/ext/VALO sparse-checkout set --no-cone --stdin
        git -C ext/UILO/ext/VALO checkout main
    fi
    # Windows: find 7-Zip where winget puts it, rather than installing MSYS2's
    if [[ $WINDOWS -eq 1 ]] && ! git -C ext/UILO/ext/VALO apply --reverse --check ../../../valo-bootstrap.patch >/dev/null 2>&1; then
        git -C ext/UILO/ext/VALO apply ../../../valo-bootstrap.patch
    fi
    bash ext/UILO/build.sh deps
fi

# ---- build ---------------------------------------------------------------
BUILD_DIR="$ROOT_DIR/build/$MODE"
[[ $DO_CLEAN -eq 1 ]] && rm -rf "$BUILD_DIR"

GENERATOR="Unix Makefiles"
command -v ninja >/dev/null 2>&1 && GENERATOR="Ninja"

say "configure ($MODE, $GENERATOR)"
cmake -S . -B "$BUILD_DIR" -G "$GENERATOR" -DCMAKE_BUILD_TYPE="$MODE" "${CONFIGURE_ARGS[@]}"
say "build"
cmake --build "$BUILD_DIR" --target llm-chat --parallel

EXE="./bin/llm-chat"
[[ $WINDOWS -eq 1 ]] && EXE="$EXE.exe"
say "done -> $EXE"
[[ $DO_RUN -eq 1 ]] && exec "$EXE"
exit 0
