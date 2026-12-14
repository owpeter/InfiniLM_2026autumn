#!/usr/bin/env bash
# Link CoreX stream publication and the six generated NineToothed trees.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
aot=$(realpath "${1:?AOT directory}")
out=${2:?new output directory}
mkdir "$out"
out=$(realpath "$out")
sdk=${COREX_HOME:-/usr/local/corex}
inc="$here/../../csrc/engine/distributed"
cd "$out"
python -B - "$aot" "${IX_PEER_PANEL_DIR:-}" "${IX_PEER_BULK_DIR:-}" "${IX_PEER_GROUP_DIR:-}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
info = json.loads((root / 'manifest.json').read_text())
variants = ['sum8_' + tile for tile in ('64_1', '128_1', '256_1', '512_1', '512_2', '1024_2')]
assert not info['lower_only'] and set(variants) == set(info['binaries']) and info.get('pitch', 32768) == 32768
with open('peer_tiles.inc', 'x') as f:
    for n in variants:
        assert hashlib.sha256((root / n / 'probe.so').read_bytes()).hexdigest() == info['binaries'][n]
        print(f'#include "{root / n / (n + ".h")}"', file=f)
    print('static decltype(&launch_sum8_64_1) const kernels[] = {', file=f)
    for n in variants:
        print('    launch_' + n + ',', file=f)
    print('};', file=f)
    for arg, tag, pitch in ((sys.argv[2], "panel", 65536), (sys.argv[3], "bulk", 1048576)):
        if not arg:
            continue
        wide = Path(arg).resolve(strict=True)
        data = json.loads((wide / 'manifest.json').read_text())
        names = [v.replace('sum8_', tag + '8_') for v in variants]
        if (data['lower_only'] or data['pitch'] != pitch or set(data['binaries']) != set(names)
                or data['source'] != info['source']):
            raise ValueError(f"{tag} table requires a matched {pitch}-pitch sum8 build")
        for n in names:
            if hashlib.sha256((wide / n / 'probe.so').read_bytes()).hexdigest() != data['binaries'][n]:
                raise ValueError(f"invalid {tag} probe {n}")
            print(f'#include "{wide / n / (n + ".h")}"', file=f)
        print('static decltype(&launch_sum8_64_1) const ' + tag + '_kernels[] = {', file=f)
        for n in names:
            print('    launch_' + n + ',', file=f)
        print('};', file=f)
    if sys.argv[4]:
        groups = Path(sys.argv[4]).resolve(strict=True)
        data = json.loads((groups / 'manifest.json').read_text())
        tables = {t: [v.replace('sum8_', t + '_') for v in variants] for t in ('quartet', 'halves')}
        if (data['lower_only'] or data['pitch'] != 2097152 or data['source'] != info['source']
                or set(data['binaries']) != {n for names in tables.values() for n in names}):
            raise ValueError("incompatible quartet/halves AOT")
        for tag, names in tables.items():
            for n in names:
                if hashlib.sha256((groups / n / 'probe.so').read_bytes()).hexdigest() != data['binaries'][n]:
                    raise ValueError(f"invalid {tag} probe {n}")
                print(f'#include "{groups / n / (n + ".h")}"', file=f)
            print('static decltype(&launch_' + names[0] + ') const ' + tag + '_kernels[] = {', file=f)
            for n in names:
                print('    launch_' + n + ',', file=f)
            print('};', file=f)
PY
flags=()
case "${IX_PEER_TRANSPORT:-volatile}" in
    full-raw8|full-raw16|full-pairs8|full-pairs16|full-vote8|full-vote16)
        flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS
               -DIX_PEER_PAIRS -DIX_PEER_PROMPT_BURST=4 "-DIX_PEER_FULL_HEIGHT=${IX_PEER_TRANSPORT##*[a-z]}")
        if [[ "$IX_PEER_TRANSPORT" == full-raw* ]]; then flags+=(-DIX_PEER_FULL_RAW); fi
        if [[ "$IX_PEER_TRANSPORT" == full-vote* ]]; then flags+=(-DIX_PEER_VOTE); fi
        ;;
    # These routes share the same mailbox lifetime and AOT reduction tree.
    # Small scatter/gather keeps the vertical row pairs, while bulk calls
    # and one-row calls use their own independent transport if selected.
    vertical-firstvote-row64|bands16vote-vertical|bands16vote-vertical-row64)
        flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS
               -DIX_PEER_PAIRS -DIX_PEER_PROMPT_BURST=4 -DIX_PEER_VERTICAL=2 -DIX_PEER_VOTE)
        if [[ "$IX_PEER_TRANSPORT" == bands* ]]; then
            [[ -n ${IX_PEER_BULK_DIR:-} ]]
            flags+=(-DIX_PEER_BANDS=16)
        fi
        if [[ "$IX_PEER_TRANSPORT" == *-row64 ]]; then flags+=(-DIX_PEER_ROW_THREADS=64); fi
        ;;
    bands4|bands8|bands16|bands4vote|bands8vote|bands16vote)
        [[ -n ${IX_PEER_BULK_DIR:-} ]]
        height=${IX_PEER_TRANSPORT#bands}
        flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS
               -DIX_PEER_PAIRS -DIX_PEER_PROMPT_BURST=4 "-DIX_PEER_BANDS=${height%vote}")
        if [[ "$IX_PEER_TRANSPORT" == *vote ]]; then flags+=(-DIX_PEER_VOTE); fi
        ;;
    vertical-mask|vertical-maskvote|vertical-first|vertical-firstvote)
        flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS
               -DIX_PEER_PAIRS -DIX_PEER_PROMPT_BURST=4)
        if [[ "$IX_PEER_TRANSPORT" == vertical-first* ]]; then
            flags+=(-DIX_PEER_VERTICAL=2)
        else
            flags+=(-DIX_PEER_VERTICAL=1)
        fi
        if [[ "$IX_PEER_TRANSPORT" == *vote ]]; then flags+=(-DIX_PEER_VOTE); fi
        ;;
    row-burst64|row-burst128|row-epoch64|row-epoch128)
        flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS
               -DIX_PEER_PAIRS -DIX_PEER_PROMPT_BURST=4 "-DIX_PEER_ROW_THREADS=${IX_PEER_TRANSPORT##*[a-z]}")
        if [[ "$IX_PEER_TRANSPORT" == row-epoch* ]]; then flags+=(-DIX_PEER_ROW_EPOCH); fi
        ;;
    prompt-pairs1|prompt-pairs4|prompt-pairs8|prompt-pairs16)
        flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS -DIX_PEER_PAIRS
               "-DIX_PEER_PROMPT_BURST=${IX_PEER_TRANSPORT#prompt-pairs}")
        ;;
    vote-cols64|vote-cols128|vote-cols256|vote-pairs64|vote-pairs128|tile-pairs64)
        flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS -DIX_PEER_PAIRS
               "-DIX_PEER_COLUMN_THREADS=${IX_PEER_TRANSPORT##*[a-z]}")
        if [[ "$IX_PEER_TRANSPORT" == vote-* ]]; then flags+=(-DIX_PEER_VOTE); fi
        if [[ "$IX_PEER_TRANSPORT" == *-pairs* ]]; then flags+=(-DIX_PEER_PAIR_COLUMNS -DIX_PEER_FIRST); fi
        ;;
    first-pair|first-warp)
        flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_PAIRS
               -DIX_PEER_PAIR_COLUMNS -DIX_PEER_FIRST)
        if [[ "$IX_PEER_TRANSPORT" == first-warp ]]; then flags+=(-DIX_PEER_WARP_RUNS); fi
        ;;
    pair-scatter) flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_PAIRS -DIX_PEER_PAIR_COLUMNS);;
    pair-group[1248]) flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS
                              -DIX_PEER_PAIRS "-DIX_PEER_ROW_GROUP=${IX_PEER_TRANSPORT#pair-group}");;
    pair-warp) flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS -DIX_PEER_PAIRS);;
    volatile) ;;
    volatile-trap) flags=(-DIX_PEER_TRAP);;
    warp-scatter-trap) flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS -DIX_PEER_WARP_RUNS);;
    columns-trap) flags=(-DIX_PEER_TRAP -DIX_PEER_COLUMNS);;
    columns-scatter-trap) flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER -DIX_PEER_COLUMNS);;
    scatter-trap) flags=(-DIX_PEER_TRAP -DIX_PEER_SCATTER);;
    scatter-bypass-trap) flags=(-DIX_PEER_COREX -DIX_PEER_TRAP -DIX_PEER_SCATTER);;
    bypass) flags=(-DIX_PEER_COREX);;
    bypass-trap) flags=(-DIX_PEER_COREX -DIX_PEER_TRAP);;
    *) echo "Unrecognized CoreX transport" >&2; exit 2 ;;
esac
if [[ -n ${IX_PEER_PANEL_DIR:-} ]]; then
    [[ ${IX_PEER_TRANSPORT:-} == prompt-pairs* ]]
    panel=$(realpath "$IX_PEER_PANEL_DIR")
    flags+=(-DIX_PEER_PANEL256)
    find "$panel" -mindepth 2 -maxdepth 2 -name '*.cpp' ! -name '*.tmp.cpp' -path '*/panel8_*/*' -print0 | \
        xargs -0 -r -P4 -n1 g++ -std=c++17 -O3 -fPIC -I"$sdk/include" -c
fi
if [[ -n ${IX_PEER_BULK_DIR:-} ]]; then
    [[ ( ${IX_PEER_TRANSPORT:-} == prompt-pairs* || ${IX_PEER_TRANSPORT:-} == bands* ) && -z ${IX_PEER_PANEL_DIR:-} ]]
    bulk=$(realpath "$IX_PEER_BULK_DIR")
    flags+=(-DIX_PEER_BULK)
    find "$bulk" -mindepth 2 -maxdepth 2 -name '*.cpp' ! -name '*.tmp.cpp' -path '*/bulk8_*/*' -print0 | \
        xargs -0 -r -P4 -n1 g++ -std=c++17 -O3 -fPIC -I"$sdk/include" -c
fi
if [[ -n ${IX_PEER_GROUP_DIR:-} ]]; then
    [[ ${IX_PEER_TRANSPORT:-} == prompt-pairs* && -z ${IX_PEER_PANEL_DIR:-} && -z ${IX_PEER_BULK_DIR:-} ]]
    group_dir=$(realpath "$IX_PEER_GROUP_DIR")
    flags+=(-DIX_PEER_GROUPS)
    find "$group_dir" -mindepth 2 -maxdepth 2 -name '*.cpp' ! -name '*.tmp.cpp' \
        \( -path '*/quartet_*/*' -o -path '*/halves_*/*' \) -print0 | \
        xargs -0 -r -P3 -n1 g++ -std=c++17 -O3 -fPIC -I"$sdk/include" -c
fi
if [[ ${IX_PEER_VOCAB:-0} == 1 ]]; then flags+=(-DIX_PEER_VOCAB); fi
if [[ -n ${IX_PEER_NORM_DIR:-} ]]; then
    norm=$(realpath "$IX_PEER_NORM_DIR")
    name=ix5_peernorm_2048_8
    python -B - "$norm" "$name" <<'PY'
import hashlib, json, pathlib, sys
root, name = pathlib.Path(sys.argv[1]), sys.argv[2]
manifest = json.loads((root / "manifest.json").read_text())
if (manifest.get("lower_only") or
        hashlib.sha256((root / name / "probe.so").read_bytes()).hexdigest() != manifest["binaries"][name]):
    raise ValueError("invalid peer norm build")
PY
    printf '#include "%s/%s/%s.h"\n' "$norm" "$name" "$name" >> peer_tiles.inc
    flags+=(-DIX_PEER_NORM)
    find "$norm/$name" -maxdepth 1 -name '*.cpp' ! -name '*.tmp.cpp' -print0 | \
        xargs -0 -r -P4 -n1 g++ -std=c++17 -O3 -fPIC -I"$sdk/include" -c
fi
if [[ -n ${IX_PEER_OWNED_NORM_DIR:-} ]]; then
    [[ ${IX_PEER_TRANSPORT:-} == prompt-pairs* && -z ${IX_PEER_PANEL_DIR:-} ]]
    owner=$(realpath "$IX_PEER_OWNED_NORM_DIR")
    name=ix5_ownednorm_2048_8
    python -B - "$owner" "$name" <<'PY'
import hashlib, json, pathlib, sys
root, name = pathlib.Path(sys.argv[1]), sys.argv[2]
manifest = json.loads((root / "manifest.json").read_text())
if (manifest.get("lower_only") or
        hashlib.sha256((root / name / "probe.so").read_bytes()).hexdigest() != manifest["binaries"][name]):
    raise ValueError("invalid peer norm build")
PY
    printf '#include "%s/%s/%s.h"\n' "$owner" "$name" "$name" >> peer_tiles.inc
    flags+=(-DIX_PEER_OWNED_NORM)
    find "$owner/$name" -maxdepth 1 -name '*.cpp' ! -name '*.tmp.cpp' -print0 | \
        xargs -0 -r -P4 -n1 g++ -std=c++17 -O3 -fPIC -I"$sdk/include" -c
fi
printf '%s\n' "${IX_PEER_TRANSPORT:-volatile}" > transport.txt
"$sdk/bin/clang++" "${flags[@]}" -std=c++17 -O3 -fPIC -x ivcore --cuda-gpu-arch=ivcore11 --cuda-path="$sdk" \
    -I"$out" -I"$inc" -I"$sdk/include" \
    -c "$here/ix_peer.cu" -o peer.o
test -s peer.o
find "$aot" -mindepth 2 -maxdepth 2 -name '*.cpp' ! -name '*.tmp.cpp' -path '*/sum8_*/*' -print0 | \
    xargs -0 -r -P4 -n1 g++ -std=c++17 -O3 -fPIC -I"$sdk/include" -c
g++ -shared -fPIC -Wl,-z,defs -Wl,-soname,libinfinilm_nt_peer.so *.o -L"$sdk/lib64" \
    -l:libcuda.so.1 -lcudart -o libinfinilm_nt_peer.so
nm -D libinfinilm_nt_peer.so > symbols.txt
for symbol in ix_peer_create ix_peer_sum ix_peer_release; do
    grep -E " T $symbol$" symbols.txt
done
if [[ ${IX_PEER_VOCAB:-0} == 1 ]]; then grep -E ' T ix_peer_vocab$' symbols.txt; fi
test "$(grep -Ec ' T launch_sum8_[0-9]+_[0-9]+$' symbols.txt)" = 6
sha256sum "$aot/manifest.json" "$here/ix_peer.cu" "$here/ix_pair_bits.h" "$here/ix_column_tiles.h" "$inc/nt_ix_peer.h" transport.txt libinfinilm_nt_peer.so > built.sha256
if [[ ${IX_PEER_TRANSPORT:-} == full-* ]]; then
    sha256sum "$here/ix_prompt_pairs.h" "$here/ix_full_pairs.h" >> built.sha256
elif [[ ${IX_PEER_TRANSPORT:-} == bands* ]]; then
    sha256sum "$here/ix_prompt_pairs.h" "$here/ix_bands.h" >> built.sha256
elif [[ ${IX_PEER_TRANSPORT:-} == vertical-* ]]; then
    sha256sum "$here/ix_prompt_pairs.h" "$here/ix_vertical.h" >> built.sha256
elif [[ ${IX_PEER_TRANSPORT:-} == row-* ]]; then
    sha256sum "$here/ix_prompt_pairs.h" "$here/ix_row_epoch.h" >> built.sha256
elif [[ ${IX_PEER_TRANSPORT:-} == prompt-pairs* ]]; then
    sha256sum "$here/ix_prompt_pairs.h" >> built.sha256
fi
if [[ ${IX_PEER_TRANSPORT:-} == bands16vote-vertical* ]]; then
    sha256sum "$here/ix_vertical.h" >> built.sha256
fi
if [[ ${IX_PEER_TRANSPORT:-} == *-row64 ]]; then
    sha256sum "$here/ix_row_epoch.h" >> built.sha256
fi
if [[ -n ${IX_PEER_NORM_DIR:-} ]]; then
    grep -E ' T ix_peer_sum_norm$' symbols.txt
    sha256sum "$norm/manifest.json" >> built.sha256
fi
if [[ -n ${IX_PEER_PANEL_DIR:-} ]]; then
    test "$(grep -Ec ' T launch_panel8_[0-9]+_[0-9]+$' symbols.txt)" = 6
    sha256sum "$panel/manifest.json" >> built.sha256
fi
if [[ -n ${IX_PEER_BULK_DIR:-} ]]; then
    test "$(grep -Ec ' T launch_bulk8_[0-9]+_[0-9]+$' symbols.txt)" = 6
    sha256sum "$bulk/manifest.json" "$here/ix_bulk.h" >> built.sha256
fi
if [[ -n ${IX_PEER_OWNED_NORM_DIR:-} ]]; then
    grep -E ' T ix_peer_owned_norm$' symbols.txt
    sha256sum "$owner/manifest.json" >> built.sha256
fi
cat built.sha256
if [[ -n ${IX_PEER_GROUP_DIR:-} ]]; then
    for kind in quartet halves; do
        test "$(grep -Ec " T launch_${kind}_[0-9]+_[0-9]+$" symbols.txt)" = 6
    done
    sha256sum "$group_dir/manifest.json" "$here/ix_groups.h" "$here/ix_group_exchange.cuh" >> built.sha256
fi
