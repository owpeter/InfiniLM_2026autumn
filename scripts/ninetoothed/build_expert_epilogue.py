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
parser.add_argument('--tp-expert-warps', type=int, choices=(1, 2, 4), default=2)
args = parser.parse_args()
passes = default_spec('triton').passes
macadir = Path(os.environ.get('MACA_PATH') or '/opt/maca')
repo = Path(__file__).resolve().parents[2]


def emit_kernel(directory, name, filename, layouts, warps, *kernel_args):
    source = args.infiniops / 'src/ninetoothed/ops' / filename
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    arguments = module.premake(*kernel_args)
    def premake():
        return arguments
    specialization = {tensor.stride_string(dim): stride for tensor, strides in zip(arguments[2], layouts)
                      for dim, stride in enumerate(strides)}
    ninetoothed.build(premake, (((), {}, {'num_warps': warps, 'num_stages': 1,
        'specialization_values': specialization}),), backend='triton', caller='cuda',
        kernel_name=name, output_dir=directory, lazy=False,
        pipeline=(*passes[:-1], 'ssa.triton.indexed_recurrence', passes[-1]))
    assert (directory / (name + '.h')).is_file()


args.output_dir.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(dir=args.output_dir) as temp:
    build = Path(temp)
    emit_kernel(build, 'infinilm_moe_shared_epilogue', 'moe_fused_dense/shared_epilogue.py',
                ((2048, 1), (2048, 1), (1, 1), (2048, 1)), 4)
    emit_kernel(build, 'infinilm_delta_gated_norm', 'rms_norm/gated.py',
                ((128, 1), (128, 1), (1,), (), (128, 1)), 1)
    expert_source = 'moe_fused_dense/kernel.py'
    emit_kernel(build, 'infinilm_tp_expert_gate', expert_source,
                ((2048, 1), (524288, 2048, 1), (10, 1), (256, 1)), args.tp_expert_warps, 'tp_gate')
    emit_kernel(build, 'infinilm_tp_expert_down', expert_source,
                ((256, 1), (262144, 128, 1), (10, 1), (2048, 1)), args.tp_expert_warps, 'tp_down')
    emit_kernel(build, 'infinilm_tp_expert_sum', expert_source,
                ((2048, 1), (10, 1), (2048, 1)), 4, 'sum')
    emit_kernel(build, 'infinilm_packed_shared_router', 'topk_softmax/shared_router.py',
                ((800, 1), (10, 1), (128, 1), (1, 1), (10, 1)), 1)
    library = build / 'libinfinilm_nt_experts.so'
    sources = sorted(p for p in build.glob('*.cpp') if not p.name.endswith('.tmp.cpp'))
    assert sources and (build/'infinilm_moe_shared_epilogue.h').is_file()
    subprocess.run([shutil.which('mxcc') or 'mxcc', '-x', 'maca', '-std=c++17', '-O3', '-shared', '-fPIC',
        '-I'+str(build), '-I'+str(repo/'csrc/models/qwen3_next'), '-I'+str(macadir/'tools/cu-bridge/include'),
        *map(str, sources), str(Path(__file__).with_name('expert_bridge.cpp')),
        '-L'+str(macadir/'lib'), '-lruntime_cu', '-lmcruntime', '-Wl,-z,defs',
        '-Wl,-soname,libinfinilm_nt_experts.so', '-o', str(library)], check=True)
    library.replace(args.output_dir / library.name)
