#!/usr/bin/env bash
# Relink the same individually validated NineToothed AOT kernels with new size selection.
set -euo pipefail
src=${1:?InfiniLM checkout}
aot=${2:?grouped_v4 AOT folder}
experts=${3:?frozen experts folder}
out=${4:?new destination}
sdk=${COREX_HOME:-/usr/local/corex}
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
test -f "$aot/plans.inc" && test -f "$experts/libinfinilm_nt_experts.so"
mkdir "$out"
inc=(-I"$aot" -I"$src/csrc/models/qwen3_next" -I"$src/scripts/ninetoothed")
g++ -O2 -std=c++17 -Wall -Wextra -Werror "${inc[@]}" "$src/scripts/ninetoothed/check_prompt_ranges.cpp" -o "$out/layout"
"$out/layout" > "$out/layout.log"
"$sdk/bin/clang++" -std=c++17 -O3 -fPIC --cuda-gpu-arch=ivcore11 --cuda-path="$sdk" \
    "${inc[@]}" -x ivcore -c "$src/scripts/ninetoothed/tp8_prompt_ranges.cu" -o "$out/ranges.o"
mapfile -t objects < "$aot/objects.txt"
sha256sum "$aot/plans.inc" "${objects[@]}" "$experts/libinfinilm_nt_experts.so" > "$out/inputs.sha256"
lib="$out/libinfinilm_nt_prompt.so"
g++ -shared -fPIC "$out/ranges.o" "${objects[@]}" -L"$sdk/lib64" -L"$experts" \
    -Wl,-z,defs -linfinilm_nt_experts -lcudart -l:libcuda.so.1 -Wl,-rpath,'$ORIGIN' \
    -Wl,-soname,libinfinilm_nt_prompt.so -o "$lib"
sha256sum "$lib"
