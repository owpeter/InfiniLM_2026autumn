# 在天数 BI-V150 上复现 Qwen3-Next TP8

本目录提供赛题 1-1、子赛题 1 的天数构建与评测入口。[技术报告](../../../reports/iluvatar/qwen3-next.md)给出性能、精度、适用范围与兼容对照的限制。只复算已归档数据时，使用 Python 3.12 即可。

```bash
# 在当前 InfiniLM 仓库根目录执行
python -B scripts/ninetoothed/biv150/test_biv150.py
python -B scripts/ninetoothed/biv150/metrics.py reports/iluvatar/results.json --markdown
```

## 环境和目录

实测用 8 张 32 GiB BI-V150、CoreX 5.0.0、GCC 13.3、CMake 3.31.8、Ninja、xmake 3.0.5 及 OpenMPI。CoreX 的计算架构为 `ivcore11`，九齿的 Triton target 为 `cuda:71:64`。使用 C++11 ABI 0。构建与运行使用同一套 CoreX 版 PyTorch 和 Triton。

| Python 3.12.11 环境 | 实测版本 |
| --- | --- |
| torch / triton | 2.10.0+corex.5.0.0 / 3.2.0+corex.5.0.0 |
| transformers / safetensors / pybind11 | 5.16.1 / 0.8.0 / 3.0.4 |
| numpy / sympy | 1.26.4 / 1.14.0 |
| datasets / pyarrow / pandas | 3.6.0 / 18.1.0 / 2.3.2 |
| huggingface-hub | 1.30.0 |

先进入包含上述依赖的环境。在空目录中的同一个 Bash 会话执行下列步骤。若评测依赖单独安装，可把 PyArrow 所在目录放入 `PYTHONPATH`，将 datasets 的补充包目录设为 `MMLU_EXTRA_PACKAGES`。评测进程在导入模型后追加该目录。构造缓存时，当前 Python 必须能直接导入 `datasets` 和 `pyarrow.parquet`。

```bash
set -eo pipefail
W=$PWD
branch='codex/iluvatar-10x'
git clone --branch "$branch" https://github.com/owpeter/InfiniLM_2026autumn.git model
git clone --branch "$branch" https://github.com/owpeter/InfiniOps_2026autumn.git ops
git clone --branch "$branch" https://github.com/owpeter/ninetoothed_2026autumn.git nt
git -C ops checkout --detach c6d687663eacc7ffeda59c0a4027fb223ecab276
git -C nt checkout --detach 98d0e9ddef0168613e9ddd2d0abedb3405a38910
# 保留发布分支的 dispatch.json 与报告，并核对其余实测代码
git -C model diff --exit-code 70d42f7466b2418aa16e0ef03d82aaa0f70fe516 HEAD -- \
    csrc python xmake.lua examples/bench.py test/bench/test_benchmark.py scripts/ninetoothed \
    ':(exclude)scripts/ninetoothed/biv150/dispatch.json' \
    ':(exclude)scripts/ninetoothed/biv150/README.md'
B="$W/model/scripts/ninetoothed/biv150"
git clone --local model reference
git clone --local ops reference-ops
git -C reference checkout --detach aad7f15105ac2da588065dec4876ffcf8e84da3f
git -C reference-ops checkout --detach b69d51be3cab011be160bd5bd22e0496b7f2eb1a
git -C reference apply --index "$B/iluvatar-compat.patch"
test "$(git -C reference write-tree)" = e8ccc63f131c3b95a8467c976acfb9825f8665b6
for repo in model reference; do
    git -C "$repo" submodule update --init third_party/spdlog third_party/json
done

export COREX_HOME=/usr/local/corex
export CUDA_HOME="$COREX_HOME" ILUVATAR_HOME="$COREX_HOME"
export PATH="$COREX_HOME/bin:/usr/local/openmpi/bin:$PATH"
export CPATH="$COREX_HOME/include:${CPATH:-}"
export LIBRARY_PATH="$COREX_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$COREX_HOME/lib64:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}"
export CXXFLAGS='-D_GLIBCXX_USE_CXX11_ABI=0'
export JOBS=3 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
git clone --depth 1 --branch v3.12.0 https://github.com/nlohmann/json.git json312
export NLOHMANN_JSON_SOURCE="$W/json312"
```

## 公共运行库

两侧须使用相同的 InfiniRT、InfiniCCL 和对应的基准 API 头文件。InfiniCore 子模块版本为 `f9d747820a9d7940eebd7a38f0ef4b2693c4231e`。已准备好该前缀时，将 `INFINI_ROOT` 指向它，可跳过下面的初始化步骤。否则在独立目录生成公共前缀，避免覆盖现有安装。

```bash
export INFINI_ROOT="$W/sdk"
git clone https://github.com/InfiniTensor/InfiniRT.git rt
git clone https://github.com/InfiniTensor/InfiniCCL.git ccl
git -C rt checkout --detach 05865f0e342d7b8836665a950b3d3cba8ef815e9
git -C ccl checkout --detach eed517b0a60d820984cdec86773742364665c4d9
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" -DWITH_ILUVATAR=ON)
cmake -S rt -B build-rt "${common[@]}" -DWITH_CPU=ON -DILUVATAR_ARCH=ivcore11 \
    -DCMAKE_CUDA_COMPILER="$COREX_HOME/bin/clang++" \
    -DCMAKE_CUDA_FLAGS='--cuda-gpu-arch=ivcore11 -fPIC -std=c++17'
cmake --build build-rt -j "$JOBS"
cmake --install build-rt
export CMAKE_PREFIX_PATH="$INFINI_ROOT:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$LD_LIBRARY_PATH"
cmake -S ccl -B build-ccl "${common[@]}" -DWITH_NCCL=ON \
    -DCMAKE_CXX_COMPILER="$COREX_HOME/bin/clang++" \
    -DCMAKE_CXX_FLAGS="$CXXFLAGS -Wno-missing-template-arg-list-after-template-kw"
cmake --build build-ccl -j "$JOBS"
cmake --install build-ccl
cmake -S reference-ops -B build-headers "${common[@]}" -DWITH_CPU=ON \
    -DWITH_TORCH=ON -DWITH_LINKED=ON -DWITH_NINETOOTHED=OFF -DILUVATAR_ARCH=ivcore11 \
    -DINFINI_OPS_OPS="$B/ops.json" -DINFINI_OPS_TORCH_COMPILE_JOBS="$JOBS" \
    -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$NLOHMANN_JSON_SOURCE" \
    -D_iluvatar_driver:FILEPATH="$COREX_HOME/lib64/libcuda.so.1"
cmake --build build-headers -j "$JOBS"
cmake --install build-headers
```

## 从源码构建

分组投影的 6 个九齿内核使用选型时的实现和编译器。请保留 `ops`、`nt` 两个克隆的完整分支历史。[构建脚本](build_aot.py) 通过 `git archive` 在构建目录内读取下列祖先提交并校验算子源码，编译进程相互独立，无需切换工作区或联网下载旧包。

| 九齿分组投影 | 内核数 | InfiniOps | NineToothed |
| --- | ---: | --- | --- |
| 门控和普通下投影 | 3 | `fd058460ad769ae5c78fa40aa427004604ebf1ea` | `acbd46106279263c816403185cc79151caa2bdde` |
| 只处理有效块的下投影 | 3 | `b4b085df7960e334a2db6dbcabd0a100eeac9619` | `19bf21b25b713b5bd4402836e6dde639bb078dfe` |

```bash
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$LD_LIBRARY_PATH"
for so in libinfinirt.so libinfiniccl.so libinfiniops.so; do
    test -s "$INFINI_ROOT/lib/$so"
done
bash "$B/build_reference.sh" "$W/reference" "$W/reference-ops" "$W/build-ref"
bash "$B/build.sh" "$W/ops" "$W/nt" "$W/build-nt"
(cd "$W/reference" && sha256sum -c "$W/build-ref/build.sha256")
sha256sum -c "$W/build-nt/build.sha256"
```

- 对照构建检查补丁后的 Git 树和 InfiniOps 提交。候选构建的六步依次为 `ops`、`experts`、`aot`、`prompt`、`peer` 和 `extension`。不指定第四个参数会依次执行六步。两侧在各自 checkout 的 `python/` 中安装扩展，须保持目录分开。
- [kernels.json](kernels.json) 与 [selections.json](selections.json) 固定编译对象和分派选择。[paged-profile.jsonl](paged-profile.jsonl) 记录分页注意力的分档测量。[record.py](record.py) 逐项检查桥接库内的 66 个入口。最终模型还链接专家、分组提示计算、TP8 通信和 InfiniOps 库。
- 以一次全新构建目录为单位保留 `build.sha256`。不同工具链、链接路径或编译元数据可能导致重建的摘要变化。复核本机一致性时，MMLU 与两批宽的性能测量必须使用各自相同的一组库。
- 正式运行前还可在独占设备上调用 `python -B "$B/../check_ix.py" "$W/build-nt/lib/libinfinilm_nt_experts.so" --device 0 --full` 做专家核数值复查。模型和其他作业须退出后再运行整套测试。

## 数据及推理

模型为 `Qwen/Qwen3-Next-80B-A3B-Instruct` 的完整 BF16 权重。MMLU 使用 `cais/mmlu` 版本 `c30699e8356da336a370243923dbaf21066bb9fe` 中包含所有学科的 test Parquet 文件。只提供数据准备代码，使用者自行准备有权访问的权重和数据。将 `MODEL` 与 `PARQUET` 设为对应的本机绝对路径。

```bash
: "${MODEL:?需要完整权重目录}"
: "${PARQUET:?需要全科 test Parquet 文件}"
python -B "$B/prepare_mmlu_cache.py" "$PARQUET" "$W/mmlu"
args=(--model "$MODEL" --cache "$W/mmlu" --lib "$W/build-nt/lib")
```

缓存生成脚本检查原始文件 SHA-256、57 科及 14,042 题。输出目录应不存在。模型配置和两份原评测程序的摘要见 [run_pair.py](run_pair.py)。下列命令均需独占八张卡，保持 0 到 7 的可见顺序。每次使用新的输出目录。

### 开发中快速排错

```bash
# 每科 4 题，先原长、后单路早停，逐题比较预测和前缀
python -Bu "$B/run_pair.py" screen "${args[@]}" --output "$W/quick-pair" --per-subject 4 --pair
# 57 科全量单路早停，仅作诊断
python -Bu "$B/run_pair.py" screen "${args[@]}" --output "$W/quick-full" --per-subject 0
```

抽样只依赖学科与题号。单路早停等待首个独立 A 到 D 后面实际出现词边界，使用原解析器复查。尾部尚无后续字符的字母、数字答案均继续生成。`--pair` 若发现预测不同或短输出并非原文前缀即报错。诊断输出只有 `screen/diagnostic.json` 和日志等记录，不能充当 MMLU 成绩。可复现实用入口采用单路模式。报告中的 63 路实验改变了调度及批宽，未纳入发布版评测入口。

### 完整准确率和性能

```bash
python -Bu "$B/run_pair.py" evaluate "${args[@]}" \
    --reference-root "$W/reference" --reference-lib "$W/build-ref/ops/src" \
    --output "$W/paired"
python -B "$B/metrics.py" "$W/paired/results.json" --markdown
```

1. 两侧分别执行原 [MMLU 程序](../../../test/bench/test_benchmark.py) 的全科 test。保持单请求、最多 32 个输出 token，无诊断早停。适配器补传 EP1 和关闭前缀缓存，核对有效配置，保存逐科结果。原解析器逐条重算，并校验 CSV 计数。
2. 对 14,042 题按原始计数判定 `100 × |正确题数之差| ≤ 14,042`。通过后才进入性能阶段。归档实验已核对并复用了同一对照的完整 MMLU 记录，以上命令从零开始运行两份 MMLU，需预留对照的完整测量时间。
3. 两侧各用两个进程运行原 [bench.py](../../../examples/bench.py)。每个批宽在同一进程测试四个长度组合。两侧共用的有效参数如下，性能脚本分别附加 `--batch-size 1` 和 `--batch-size 16`。

```text
--device iluvatar --tp 8 --pp 1 --ep 1 --moe-ep-backend disabled
--enable-paged-attn --attn flash-attn --block-size 256 --disable-prefix-caching
--top-k 1 --top-p 1.0 --temperature 1.0 --warmup
```

性能入口另加 `--input-len 32,1024 --output-len 32,1024`。MMLU 另加 `--bench mmlu --backend infinilm --subject all --split test --max-new-tokens 32`、缓存和输出路径。不要拆成八个独立进程，短长度组合单独运行时会改变缓存容量。

原始命令、退出码和运行日志保存在各子目录。用于本地审计的逐题结果包含题目或模型输出，请勿将运行目录提交到公开仓库。随报告发布的 [results.json](../../../reports/iluvatar/results.json) 只提取汇总数据，增加了实测版本、文件摘要与运行开关。
