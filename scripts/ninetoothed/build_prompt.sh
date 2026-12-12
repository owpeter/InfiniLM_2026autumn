#!/usr/bin/env bash
# Compile the model-private input layout against the exact frozen TP8 AOT library.
set -euo pipefail
cd "$(dirname "$0")/../.."
phase=${1:-all}
case "$phase" in
    all|layout|host) ;;
    *) echo 'usage: build_prompt.sh [all|layout|host]' >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=""
sdk=${COREX_HOME:-/usr/local/corex}
out=${INFINILM_NT_EXPERTS_DIR:-$PWD/build/ixnt}
export INFINILM_NT_PARALLEL_PROMPT=1 INFINILM_NT_EXPERTS_DIR="$out"
mkdir -p "$out"
if [[ $phase == all || $phase == host ]]; then
    g++ -O2 -std=c++17 -Wall -Wextra -Werror -Icsrc/models/qwen3_next \
        scripts/ninetoothed/check_prompt_layout.cpp -o "$out/layout-cpu"
    for mode in both:3 short:1 long:2 off:0; do
        INFINILM_IX_NT_PROMPT=${mode%:*} "$out/layout-cpu" "${mode#*:}"
    done
    if [[ $phase == host ]]; then exit 0; fi
fi
test -f "$out/libinfinilm_nt_experts.so"
python -c 'from pathlib import Path; import sys; from ninetoothed.backends.materializers.cpp import write_header; write_header(Path(sys.argv[1]))' "$out"
"$sdk/bin/clang++" -std=c++17 -O3 -fPIC --cuda-gpu-arch=ivcore11 --cuda-path="$sdk" \
    -I"$out" -Icsrc/models/qwen3_next -x ivcore -c scripts/ninetoothed/tp8_prompt_layout.cu -o "$out/nt_prompt.o"
g++ -shared -fPIC "$out/nt_prompt.o" -L"$sdk/lib64" -L"$out" -Wl,-z,defs \
    -linfinilm_nt_experts -lcudart -l:libcuda.so.1 -Wl,-rpath,'$ORIGIN' \
    -Wl,-soname,libinfinilm_nt_prompt.so -o "$out/libinfinilm_nt_prompt.so"
if [[ $phase == all ]]; then
    bash scripts/ninetoothed/build_ix.sh extension
    cp "$out/libinfinilm_nt_prompt.so" python/infinilm/_lib/
fi
