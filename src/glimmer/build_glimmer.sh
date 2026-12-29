#!/usr/bin/env bash
# Linux build of the Ember-Glimmer worker -> src/glimmer/build/glimmer_worker
# Needs the CUDA toolkit 12.0+ (12.8+ for Blackwell) and g++ 10+. Usage: [EMBER_CUDA_ARCH=...] src/glimmer/build_glimmer.sh
#
# Environment:
#   EMBER_CUDA_ARCH   target GPUs, comma/semicolon/space separated (default: 89).
#                       80 = A100, 86 = RTX 30xx / A10 / A40, 89 = RTX 40xx / L4 / L40S, 120a = RTX 50xx (CUDA 12.8+)
#                     Examples: 89 | 80,86,89 | 89,120a. A trailing "+ptx" also embeds PTX for the last one.
#                     "auto" builds for the GPUs nvidia-smi reports, or 89 when it reports none.
#   NVCC              nvcc to use (default: PATH, then $CUDA_HOME/bin, /usr/local/cuda/bin)
#   NVCC_CCBIN        host compiler passed to nvcc -ccbin (default: nvcc's own choice, usually g++)
#   EMBER_NVCC_FLAGS  extra nvcc flags, e.g. "-allow-unsupported-compiler" or "-lineinfo"
#   EMBER_NVCC_THREADS  parallel nvcc passes (default 4)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/glimmer_worker.cu"
OUT_DIR="$HERE/build"
OUT="$OUT_DIR/glimmer_worker"

die() {
    echo "BUILD FAILED: $*" >&2
    exit 1
}

[ -f "$SRC" ] || die "source not found: $SRC"

# --- nvcc ---------------------------------------------------------------------------------------------------------
NVCC_BIN="${NVCC:-}"
if [ -z "$NVCC_BIN" ]; then
    if command -v nvcc >/dev/null 2>&1; then
        NVCC_BIN="$(command -v nvcc)"
    else
        for d in "${CUDA_HOME:-}" "${CUDA_PATH:-}" /usr/local/cuda; do
            if [ -n "$d" ] && [ -x "$d/bin/nvcc" ]; then
                NVCC_BIN="$d/bin/nvcc"
                break
            fi
        done
    fi
fi
[ -n "$NVCC_BIN" ] && [ -x "$NVCC_BIN" ] ||
    die "nvcc not found. Install the CUDA toolkit (12.x or 13.x), then add its bin/ to PATH or set CUDA_HOME/NVCC."

NVCC_VERSION_TEXT="$("$NVCC_BIN" --version 2>&1)" || die "'$NVCC_BIN --version' failed:
$NVCC_VERSION_TEXT"
CUDA_VER="$(printf '%s\n' "$NVCC_VERSION_TEXT" | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p' | head -n 1)"
[ -n "$CUDA_VER" ] || die "could not read the CUDA release from nvcc --version:
$NVCC_VERSION_TEXT"
CUDA_MAJOR="${CUDA_VER%%.*}"
CUDA_MINOR="${CUDA_VER#*.}"
[ "$CUDA_MAJOR" -ge 12 ] || die "CUDA $CUDA_VER is too old: -std=c++20 device code needs CUDA 12.0 or newer."

# --- host compiler ------------------------------------------------------------------------------------------------
HOST_CXX="${NVCC_CCBIN:-g++}"
command -v "$HOST_CXX" >/dev/null 2>&1 ||
    die "host compiler '$HOST_CXX' not found. Install g++ (>= 10 for C++20) or set NVCC_CCBIN."
HOST_VERSION_TEXT="$("$HOST_CXX" --version 2>&1 | head -n 1)"

# --- architectures ------------------------------------------------------------------------------------------------
ARCH_SPEC="${EMBER_CUDA_ARCH:-89}"
WANT_PTX=0
case "$ARCH_SPEC" in
    *+ptx) WANT_PTX=1; ARCH_SPEC="${ARCH_SPEC%+ptx}" ;;
esac
ARCH_NOTE=""
if [ "$ARCH_SPEC" = auto ]; then
    ARCH_SPEC=""
    CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)"
    for cap in $(printf '%s\n' "$CAPS" | tr -d ' ' | sort -u); do
        [[ "$cap" =~ ^([0-9]+)\.([0-9])$ ]] || continue
        a="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
        # sm_12x uses the arch-specific "a" target, like build_glimmer.cmd
        if [ "${BASH_REMATCH[1]}" -ge 12 ]; then a="${a}a"; fi
        ARCH_SPEC="$ARCH_SPEC $a"
    done
    if [ -n "$ARCH_SPEC" ]; then
        ARCH_NOTE=" (auto: detected by nvidia-smi)"
    else
        ARCH_SPEC=89
        ARCH_NOTE=" (auto: nvidia-smi reported no GPU, using the default)"
    fi
fi
GENCODE=()
ARCHS=()
for a in ${ARCH_SPEC//[,;]/ }; do
    a="${a#sm_}"
    a="${a#compute_}"
    [[ "$a" =~ ^[0-9]{2,3}[af]?$ ]] || die "invalid entry '$a' in EMBER_CUDA_ARCH='${EMBER_CUDA_ARCH:-89}' (expected e.g. 89, 86, 120a)"
    num="${a%[af]}"
    [ "$num" -ge 80 ] || die "sm_$a is not supported: the kernels use mma.sync/cp.async and need sm_80 or newer."
    if [ "$num" -ge 120 ] && { [ "$CUDA_MAJOR" -lt 12 ] || { [ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -lt 8 ]; }; }; then
        die "sm_$a needs CUDA 12.8 or newer (found $CUDA_VER)."
    fi
    GENCODE+=(-gencode "arch=compute_$a,code=sm_$a")
    ARCHS+=("$a")
done
[ "${#ARCHS[@]}" -gt 0 ] || die "EMBER_CUDA_ARCH is empty."
if [ "$WANT_PTX" -eq 1 ]; then
    last="${ARCHS[${#ARCHS[@]}-1]}"
    GENCODE+=(-gencode "arch=compute_$last,code=compute_$last")
fi

CCBIN_ARGS=()
[ -n "${NVCC_CCBIN:-}" ] && CCBIN_ARGS=(-ccbin "$NVCC_CCBIN")
read -r -a EXTRA_FLAGS <<<"${EMBER_NVCC_FLAGS:-}"

echo "== Ember-Glimmer Linux build"
echo "nvcc:      $NVCC_BIN"
printf '%s\n' "$NVCC_VERSION_TEXT" | sed 's/^/           /'
echo "host c++:  $HOST_CXX: $HOST_VERSION_TEXT"
echo "archs:     ${ARCHS[*]}$([ "$WANT_PTX" -eq 1 ] && echo ' +ptx')$ARCH_NOTE"
echo "output:    $OUT"

mkdir -p "$OUT_DIR"
rm -f "$OUT"
# ${a[@]+"${a[@]}"}: empty arrays are "unbound" under set -u in bash < 4.4
# -pthread: the stdin reader thread (src/worker/command_reader.hpp) needs it with glibc < 2.34
CMD=("$NVCC_BIN" -std=c++20 -O3 --use_fast_math --threads "${EMBER_NVCC_THREADS:-4}" -Xcompiler -pthread -lpthread
     ${CCBIN_ARGS[@]+"${CCBIN_ARGS[@]}"} "${GENCODE[@]}" ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} "$SRC" -o "$OUT")
echo "command:   ${CMD[*]}"

START=$(date +%s)
if ! "${CMD[@]}"; then
    cat >&2 <<EOF
BUILD FAILED after $(( $(date +%s) - START ))s (nvcc $CUDA_VER, $HOST_VERSION_TEXT, archs ${ARCHS[*]}).
Hints:
  - "unsupported GNU version": set NVCC_CCBIN to an older g++ (e.g. g++-12) or EMBER_NVCC_FLAGS=-allow-unsupported-compiler
  - C++20 errors from the host compiler: g++ 10 or newer is required
  - "Unsupported gpu architecture": this nvcc ($CUDA_VER) does not know one of: ${ARCHS[*]}
EOF
    exit 1
fi
[ -x "$OUT" ] || die "nvcc reported success but $OUT is missing."

# Prove that each requested cubin is in the binary (a missing one only shows up at run time on the GPU)
if command -v cuobjdump >/dev/null 2>&1 || [ -x "$(dirname "$NVCC_BIN")/cuobjdump" ]; then
    CUOBJDUMP="$(command -v cuobjdump 2>/dev/null || echo "$(dirname "$NVCC_BIN")/cuobjdump")"
    ELF_LIST="$("$CUOBJDUMP" --list-elf "$OUT" 2>&1 || true)"
    for a in "${ARCHS[@]}"; do
        printf '%s\n' "$ELF_LIST" | grep -q "sm_$a" || die "cuobjdump finds no sm_$a cubin in $OUT:
$ELF_LIST"
    done
    echo "cubins:    $(printf '%s\n' "$ELF_LIST" | grep -o 'sm_[0-9]*[af]*' | sort -u | tr '\n' ' ')"
else
    echo "cubins:    not checked (cuobjdump not found)"
fi

echo "BUILD OK: $OUT ($(( $(date +%s) - START ))s, archs ${ARCHS[*]})"
