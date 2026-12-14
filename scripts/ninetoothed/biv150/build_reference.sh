#!/usr/bin/env bash
# Supply a separate reference checkout with iluvatar-compat.patch applied to the
# index. Only the two long-prefill allocation fixes belong in that tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
ref=$(realpath "${1:?separate patched InfiniLM checkout}")
ops=$(realpath "${2:?InfiniOps at b69d51b}")
out=$(realpath -m "${3:?new output directory}")
: "${INFINI_ROOT:?Set the matching InfiniRT, InfiniCCL and InfiniOps header and library prefix}"
test "$(git -C "$ref" write-tree)" = e8ccc63f131c3b95a8467c976acfb9825f8665b6
test "$(git -C "$ops" rev-parse HEAD)" = b69d51be3cab011be160bd5bd22e0496b7f2eb1a
git -C "$ref" diff --exit-code --ignore-submodules=all
git -C "$ops" diff --exit-code --ignore-submodules=all HEAD
mkdir "$out"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 JOBS=${JOBS:-3}
export COREX_HOME=${COREX_HOME:-/usr/local/corex}
export CUDA_HOME="$COREX_HOME" ILUVATAR_HOME="$COREX_HOME"
export PATH="$COREX_HOME/bin:$PATH"
export CPATH="$COREX_HOME/include:${CPATH:-}"
export LIBRARY_PATH="$COREX_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$COREX_HOME/lib64:${LD_LIBRARY_PATH:-}"
for name in ${!INFINILM_NT_@} ${!INFINILM_IX_@}; do unset "$name"; done
extra=()
if [[ -n ${NLOHMANN_JSON_SOURCE:-} ]]; then
    extra+=("-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$(realpath "$NLOHMANN_JSON_SOURCE")")
fi
cmake -S "$ops" -B "$out/ops" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$out/ops/install" -DWITH_CPU=ON -DWITH_ILUVATAR=ON \
    -DWITH_TORCH=ON -DWITH_LINKED=ON -DILUVATAR_ARCH=ivcore11 \
    -DINFINI_OPS_OPS="$here/ops.json" -DINFINI_OPS_TORCH_COMPILE_JOBS="$JOBS" \
    -DWITH_NINETOOTHED=OFF -D_iluvatar_driver:FILEPATH="$COREX_HOME/lib64/libcuda.so.1" "${extra[@]}"
cmake --build "$out/ops" --target infiniops -j "$JOBS"
test -s "$out/ops/src/libinfiniops.so"
export LD_LIBRARY_PATH="$out/ops/src:$LD_LIBRARY_PATH"
export PYBIND11_INCLUDE=$(python -c 'import pybind11; print(pybind11.get_include())')
export PYTHON_INCLUDE_DIR=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
export INFINILM_CXX11_ABI=0 XMAKE_ROOT=y
cd "$ref"
xmake f -y -m release --cxx11-abi=0
xmake build -j "$JOBS" _infinilm
xmake install -y infinilm_runtime
xmake install -y _infinilm
if readelf -d python/_infinilm*.so | grep 'libinfinilm_nt_'; then exit 1; fi
sha256sum python/_infinilm*.so "$out/ops/src/libinfiniops.so" > "$out/build.sha256"
echo "Reference libraries in $ref/python and $out/ops/src"
