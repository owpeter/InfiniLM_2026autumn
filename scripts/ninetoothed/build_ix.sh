#!/usr/bin/env bash
# Run in an isolated copy of InfiniLM after sourcing the Iluvatar environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${INFINI_ROOT:?set the target InfiniCore installation prefix}"
: "${IX_OPS:?set IX_OPS to the matching NineToothed-enabled InfiniOps source}"
export COREX_HOME=${COREX_HOME:-/usr/local/corex}
export NINETOOTHED_CUDA_COMPILER=${NINETOOTHED_CUDA_COMPILER:-$COREX_HOME/bin/nvcc}
export INFINILM_NT_EXPERTS_DIR=${INFINILM_NT_EXPERTS_DIR:-$PWD/build/ixnt}
export LD_LIBRARY_PATH=$INFINILM_NT_EXPERTS_DIR:$INFINI_ROOT/lib:$COREX_HOME/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$PWD/python:${PYTHONPATH:-}
export XMAKE_ROOT=y INFINILM_CXX11_ABI=0
export PYBIND11_INCLUDE=$(python -c 'import pybind11; print(pybind11.get_include())')
export PYTHON_INCLUDE_DIR=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
phase=${1:-all}
case "$phase" in
    aot|extension|check|all) ;;
    *) echo 'usage: build_ix.sh [aot|extension|check|all]' >&2; exit 2 ;;
esac
if [[ $phase == aot || $phase == all ]]; then
    python -u scripts/ninetoothed/build_expert_epilogue.py \
        --infiniops "$IX_OPS" --output-dir "$INFINILM_NT_EXPERTS_DIR" \
        --tp-expert-warps "${IX_WARPS:-2}"
fi
if [[ $phase == check || $phase == all ]]; then
    python -u scripts/ninetoothed/check_ix.py "$INFINILM_NT_EXPERTS_DIR/libinfinilm_nt_experts.so"
fi
if [[ $phase == extension || $phase == all ]]; then
    xmake f -y -m release --cxx11-abi=0
    xmake build -j "${JOBS:-8}" _infinilm
    xmake install -y infinilm_runtime
    xmake install -y _infinilm
    cp "$INFINILM_NT_EXPERTS_DIR/libinfinilm_nt_experts.so" python/infinilm/_lib/
    python - <<'PY'
import pathlib
import torch, _infinilm
p = pathlib.Path(_infinilm.__file__).resolve()
assert p.parent == pathlib.Path('python').resolve(), p
print('extension', p)
for lib in ('libinfiniops.so', 'libinfinilm_nt_experts.so'):
    paths = {s.split()[-1] for s in pathlib.Path('/proc/self/maps').read_text().splitlines() if s.endswith('/' + lib)}
    assert len(paths) == 1, paths
    print(lib, paths)
PY
fi
