#!/usr/bin/env bash
# Build in a clean checkout and an independent output directory. Never install
# the candidate libraries over those used for the reference.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
scripts=$(dirname "$here")
model=$(cd "$scripts/../.." && pwd -P)
ops=$(realpath "${1:?InfiniOps checkout}")
nt=$(realpath "${2:?NineToothed checkout}")
out=$(realpath -m "${3:?new build directory}")
phase=${4:-all}
case "$phase" in all|ops|experts|aot|prompt|peer|extension) ;;
    *) echo "unknown phase $phase" >&2; exit 2;;
esac
test -s "$ops/src/ninetoothed/ops/iluvatar_paged/build.py"
test -s "$nt/src/ninetoothed/__init__.py"
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 JOBS=${JOBS:-3}
export COREX_HOME=${COREX_HOME:-/usr/local/corex}
export CUDA_HOME="$COREX_HOME" ILUVATAR_HOME="$COREX_HOME"
export PATH="$COREX_HOME/bin:$PATH"
export CPATH="$COREX_HOME/include:${CPATH:-}"
export LIBRARY_PATH="$COREX_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$COREX_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$nt/src:${PYTHONPATH:-}"
export NINETOOTHED_CUDA_COMPILER="$COREX_HOME/bin/nvcc" NINETOOTHED_TRITON_TARGET=cuda:71:64
export TRITON_LIBDEVICE_PATH="$COREX_HOME/nvvm/libdevice/libdevice.compute_bi.10.bc"
export NINETOOTHED_CACHE_DIR="$out/nt-cache" TRITON_CACHE_DIR="$out/triton-cache"
# Prevent instrumented builds or process-local tile overrides leaking into the model.
for name in ${!INFINILM_NT_@} ${!IX_PEER_@}; do unset "$name"; done
transport=$(cat "$here/transport.txt")
bulk=()
case "$transport" in
    prompt-pairs4|vertical-firstvote) ;;
    bands16vote|bands16vote-vertical)
        bulk=(--bulk)
        export IX_PEER_BULK_DIR="$out/bulk8" INFINILM_NT_IX_BAND_PROMPT=1;;
    *) echo "invalid transport $transport" >&2; exit 2;;
esac

if [[ $phase == ops || $phase == all ]]; then
    export INFINI_OPS_IX_DUAL_PROFILE="$here/paged-profile.jsonl"
    extra=()
    if [[ -n ${NLOHMANN_JSON_SOURCE:-} ]]; then
        extra+=("-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$(realpath "$NLOHMANN_JSON_SOURCE")")
    fi
    cmake -S "$ops" -B "$out/ops" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$out/ops/install" -DWITH_CPU=ON -DWITH_ILUVATAR=ON \
        -DWITH_TORCH=ON -DWITH_LINKED=ON -DILUVATAR_ARCH=ivcore11 \
        -DINFINI_OPS_OPS="$here/ops.json" -DINFINI_OPS_TORCH_COMPILE_JOBS="$JOBS" \
        -DWITH_NINETOOTHED=ON -DNINETOOTHED_PYTHON_EXECUTABLE="$(command -v python)" \
        -D_iluvatar_driver:FILEPATH="$COREX_HOME/lib64/libcuda.so.1" "${extra[@]}"
    cmake --build "$out/ops" --target infiniops -j "$JOBS"
    python -B - "$ops" "$out/ops/src/ninetoothed/iluvatar_paged" <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "src/ninetoothed/ops/iluvatar_paged"))
from dual_schedule import read_table
policy = read_table(os.environ["INFINI_OPS_IX_DUAL_PROFILE"])
if len(policy) != 16 or policy != json.loads((Path(sys.argv[2]) / "ix_paged_policy.json").read_text()):
    raise ValueError("missing measured paged attention table")
PY
    cp "$out/ops/src/ninetoothed/iluvatar_paged/ix_paged_policy.json" "$out/ops/src/"
fi

if [[ $phase == experts || $phase == all ]]; then
    python -Bu "$scripts/build_expert_epilogue.py" --infiniops "$ops" \
        --output-dir "$out/experts" --direct-compiler "$nt/src" --biv150-profile
fi
if [[ $phase == aot || $phase == all ]]; then
    python -Bu "$here/build_aot.py" "$ops" "$out" --nt "$nt" --jobs "$JOBS" "${bulk[@]}"
    python -B "$here/record.py" "$out"
fi
if [[ $phase == prompt || $phase == all ]]; then
    bash "$scripts/link_ranges.sh" "$model" "$out/aot" "$out/experts" "$out/prompt" \
        "$out/extras" "" "$out/extras"
fi
if [[ $phase == peer || $phase == all ]]; then
    IX_PEER_NORM_DIR="$out/extras" IX_PEER_TRANSPORT="$transport" \
        bash "$scripts/link_peer.sh" "$out/sum8" "$out/peer"
    (cd "$out/peer" && sha256sum --status -c built.sha256)
fi
if [[ $phase == extension || $phase == all ]]; then
    : "${INFINI_ROOT:?Set the isolated InfiniCore runtime prefix}"
    test "$(cat "$out/peer/transport.txt")" = "$transport"
    mkdir "$out/lib"
    for item in ops/src/libinfiniops.so experts/libinfinilm_nt_experts.so aot/libinfinilm_nt_biv150.so \
                prompt/libinfinilm_nt_prompt.so peer/libinfinilm_nt_peer.so; do
        test -s "$out/$item"
        ln -s "$out/$item" "$out/lib/"
    done
    export IX_OPS="$ops" INFINILM_NT_EXPERTS_DIR="$out/lib"
    export INFINILM_NT_PARALLEL_PROMPT=1 INFINILM_NT_BIV150=1
    for flag in LOAD_ROWS DECODE_STORAGE EQUAL_ROWS PMIX STREAM INPUT_PACKET SMALL HEADS TAILS \
                PEER SUM_NORM CODEC TUNED BLOCK PROMPT_DELTA STEP RANK_MAX; do
        export "INFINILM_NT_IX_$flag=1"
    done
    bash "$scripts/build_ix.sh" extension
    cp "$out/lib"/libinfinilm_nt_{biv150,peer,prompt}.so "$model/python/infinilm/_lib/"
    nm -D "$model"/python/_infinilm*.so > "$out/model-symbols.txt"
    for symbol in ix_swap_prompt_requests ix_mixed_prompt ix_stream ix_rank_resolve ix_peer_sum_norm; do
        grep -E " U $symbol$" "$out/model-symbols.txt"
    done
    if grep -E ' T ix_(storage|packet|step)_trial' "$out/model-symbols.txt"; then exit 1; fi
    sha256sum "$model"/python/_infinilm*.so "$out"/lib/*.so > "$out/build.sha256"
    echo "Verified extension and five libraries in $out/build.sha256"
fi
