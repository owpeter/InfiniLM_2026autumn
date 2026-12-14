#!/usr/bin/env bash
# Relink the same individually validated NineToothed AOT kernels with new size selection.
set -euo pipefail
src=${1:?InfiniLM checkout}
aot=${2:?grouped_v4 AOT folder}
experts=${3:?frozen experts folder}
out=${4:?new destination}
mix=${5:-}  # Optional directory of checked ix5_pmix probes.
planes=${6:-}  # Optional checked contiguous plane fold and reassembly.
match=${7:-}  # Optional verified ix5_psame directory.
sdk=${COREX_HOME:-/usr/local/corex}
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
test -f "$aot/plans.inc" && test -f "$experts/libinfinilm_nt_experts.so"
mkdir "$out"
inc=(-I"$aot" -I"$src/csrc/models/qwen3_next" -I"$src/scripts/ninetoothed")
g++ -O2 -std=c++17 -Wall -Wextra -Werror "${inc[@]}" "$src/scripts/ninetoothed/check_prompt_ranges.cpp" -o "$out/layout"
"$out/layout" > "$out/layout.log"
if [[ -n "$match" ]]; then
    row_name=ix5_psame_1024_2
    test -s "$match/$row_name/$row_name.h"
    inc+=("-DIX_MATCH_ROWS=launch_$row_name")
fi
"$sdk/bin/clang++" -std=c++17 -O3 -fPIC --cuda-gpu-arch=ivcore11 --cuda-path="$sdk" \
    "${inc[@]}" -x ivcore -c "$src/scripts/ninetoothed/tp8_prompt_ranges.cu" -o "$out/ranges.o"
mapfile -t objects < "$aot/objects.txt"
sha256sum "$aot/plans.inc" "${objects[@]}" "$experts/libinfinilm_nt_experts.so" > "$out/inputs.sha256"
if [[ -n "$mix" ]]; then
    kernel="$mix/ix5_pmix_20256_2"
    test -f "$kernel/ix5_pmix_20256_2.h"
    python -B - "$mix" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
name = "ix5_pmix_20256_2"
meta = json.loads((root / "manifest.json").read_text())
if hashlib.sha256((root / name / "probe.so").read_bytes()).hexdigest() != meta["binaries"][name]:
    raise RuntimeError("Mismatched prompt fold probe")
PY
    sources=("$src/scripts/ninetoothed/tp8_prompt_mix.cpp")
    for f in "$kernel"/*.cpp; do
        [[ "$f" == *.tmp.cpp ]] || sources+=("$f")
    done
    for f in "${sources[@]}"; do
        obj="$out/${f##*/}.o"
        g++ -std=c++17 -O3 -fPIC "${inc[@]}" -I"$kernel" -c "$f" -o "$obj"
        objects+=("$obj")
    done
    sha256sum "$mix/manifest.json" "$kernel/probe.so" "${sources[@]}" > "$out/mix.sha256"
fi
if [[ -n "$planes" ]]; then
    test -n "$mix"
    names=(ix5_pwire_10512_2 ix5_pjoinrows_80512_4)
    python -B - "$planes" "${names[@]}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
meta = json.loads((root / "manifest.json").read_text())
for name in sys.argv[2:]:
    if hashlib.sha256((root / name / "probe.so").read_bytes()).hexdigest() != meta["binaries"][name]:
        raise RuntimeError("Mismatched prompt plane kernel " + name)
PY
    inputs=("$planes/manifest.json")
    srcs=("$src/scripts/ninetoothed/tp8_prompt_split.cpp")
    for name in "${names[@]}"; do
        inc+=("-I$planes/$name")
        inputs+=("$planes/$name/probe.so")
        for f in "$planes/$name"/*.cpp; do
            [[ "$f" == *.tmp.cpp ]] || srcs+=("$f")
        done
    done
    for f in "${srcs[@]}"; do
        obj="$out/plane_${#objects[@]}.o"
        g++ -std=c++17 -O3 -fPIC "${inc[@]}" -c "$f" -o "$obj"
        objects+=("$obj")
    done
    sha256sum "${inputs[@]}" "${srcs[@]}" > "$out/planes.sha256"
fi
if [[ -n "$match" ]]; then
    python -B - "$match" "$row_name" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
root, name = Path(sys.argv[1]), sys.argv[2]
meta = json.loads((root / "manifest.json").read_text())
if hashlib.sha256((root / name / "probe.so").read_bytes()).hexdigest() != meta["binaries"][name]:
    raise RuntimeError("Mismatched row matcher " + name)
PY
    kernel="$match/$row_name"
    srcs=()
    for f in "$kernel"/*.cpp; do
        [[ "$f" == *.tmp.cpp ]] && continue
        obj="$out/match_${#objects[@]}.o"
        g++ -std=c++17 -O3 -fPIC "${inc[@]}" -I"$kernel" -c "$f" -o "$obj"
        srcs+=("$f")
        objects+=("$obj")
    done
    sha256sum "$match/manifest.json" "$kernel/probe.so" "${srcs[@]}" > "$out/match.sha256"
fi
lib="$out/libinfinilm_nt_prompt.so"
g++ -shared -fPIC "$out/ranges.o" "${objects[@]}" -L"$sdk/lib64" -L"$experts" \
    -Wl,-z,defs -linfinilm_nt_experts -lcudart -l:libcuda.so.1 -Wl,-rpath,'$ORIGIN' \
    -Wl,-soname,libinfinilm_nt_prompt.so -o "$lib"
sha256sum "$lib"
