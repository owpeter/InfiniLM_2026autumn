"""Build the model-private MetaX AOT library from the matching InfiniOps checkout."""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import torch  # Initialize the vendor runtime before NineToothed.
import ninetoothed
from ninetoothed.compiler.passes import default_spec

parser = argparse.ArgumentParser()
parser.add_argument('--infiniops', type=Path, required=True)
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
source = args.infiniops / 'src/ninetoothed/ops/moe_fused_dense/shared_epilogue.py'
spec = importlib.util.spec_from_file_location('nt_expert_source', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
arguments = module.premake()


def premake():
    return arguments


layouts = ((2048, 1), (2048, 1), (1, 1), (2048, 1))
specialization = {tensor.stride_string(dim): stride for tensor, strides in zip(arguments[2], layouts)
                  for dim, stride in enumerate(strides)}
passes = default_spec('triton').passes
macadir = Path(os.environ.get('MACA_PATH') or '/opt/maca')
repo = Path(__file__).resolve().parents[2]
args.output_dir.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(dir=args.output_dir) as temp:
    build = Path(temp)
    ninetoothed.build(premake, (((), {}, {'num_warps': 4, 'num_stages': 1,
        'specialization_values': specialization}),), backend='triton', caller='cuda',
        kernel_name='infinilm_moe_shared_epilogue', output_dir=build, lazy=False,
        pipeline=(*passes[:-1], 'ssa.triton.indexed_recurrence', passes[-1]))
    library = build / 'libinfinilm_nt_experts.so'
    sources = sorted(p for p in build.glob('*.cpp') if not p.name.endswith('.tmp.cpp'))
    assert sources and (build/'infinilm_moe_shared_epilogue.h').is_file()
    subprocess.run([shutil.which('mxcc') or 'mxcc', '-x', 'maca', '-std=c++17', '-O3', '-shared', '-fPIC',
        '-I'+str(build), '-I'+str(repo/'csrc/models/qwen3_next'), '-I'+str(macadir/'tools/cu-bridge/include'),
        *map(str, sources), str(Path(__file__).with_name('expert_bridge.cpp')),
        '-L'+str(macadir/'lib'), '-lruntime_cu', '-lmcruntime', '-Wl,-z,defs',
        '-Wl,-soname,libinfinilm_nt_experts.so', '-o', str(library)], check=True)
    library.replace(args.output_dir / library.name)
