"""Build the model-private Iluvatar TP8 AOT library from the matching InfiniOps checkout."""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch  # Initialize the vendor runtime before NineToothed.
import ninetoothed
from ninetoothed.compiler.passes import default_spec

parser = argparse.ArgumentParser()
parser.add_argument('--infiniops', type=Path, required=True)
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--tp-expert-warps', type=int, choices=(1, 2, 4), default=2)
parser.add_argument('--direct-compiler', type=Path,
                    help='NineToothed src directory with CoreX alignment support for direct GEMV')
parser.add_argument('--direct-b16-only', action='store_true')
parser.add_argument('--biv150-profile', action='store_true',
                    help='Export headers and use the 128 x 16 routed down projection for TP8 batch 16')
args = parser.parse_args()
if args.biv150_profile and not args.direct_compiler:
    parser.error('--biv150-profile requires --direct-compiler')
if args.direct_b16_only and not args.direct_compiler:
    parser.error('--direct-b16-only requires --direct-compiler')
passes = default_spec('triton').passes
sdk = Path(os.environ.get('COREX_HOME') or '/usr/local/corex')
repo = Path(__file__).resolve().parents[2]


def emit_kernel(directory, name, filename, layouts, warps, *kernel_args, block_elements=4096):
    print('Generating', name, flush=True)
    source = (Path(__file__).with_name(filename) if '/' not in filename
              else args.infiniops / 'src/ninetoothed/ops' / filename)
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
        pipeline=(*passes[:-1], 'ssa.triton.indexed_recurrence', passes[-1]),
        pass_options={'ssa.triton.indexed_recurrence': {'max_block_elements': block_elements}})
    assert (directory / (name + '.h')).is_file()


args.output_dir.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(dir=args.output_dir) as temp:
    build = Path(temp)
    emit_kernel(build, 'infinilm_moe_shared_gate', 'tp8_epilogue.py',
                ((2048, 1), (1, 1), (2048, 1)), 4, 'gate')
    emit_kernel(build, 'infinilm_moe_shared_add', 'tp8_epilogue.py',
                ((2048, 1), (2048, 1)), 4, 'add')
    emit_kernel(build, 'infinilm_delta_gated_norm', 'rms_norm/gated.py',
                ((128, 1), (128, 1), (1,), (), (128, 1)), 1)
    expert_source = 'tp8.py'
    emit_kernel(build, 'infinilm_tp_expert_gate', expert_source,
                ((2048, 1), (262144, 2048, 1), (10, 1), (128, 1)), args.tp_expert_warps, 'tp_gate')
    emit_kernel(build, 'infinilm_tp_expert_down', expert_source,
                ((128, 1), (131072, 64, 1), (10, 1), (2048, 1)), args.tp_expert_warps, 'tp_down')
    emit_kernel(build, 'infinilm_tp_expert_sum', expert_source,
                ((2048, 1), (10, 1), (2048, 1)), 4, 'sum')
    emit_kernel(build, 'infinilm_packed_shared_router', 'tp8_router.py',
                ((672, 1), (10, 1), (64, 1), (1, 1), (10, 1)), 1)
    grouped = 'moe_fused_dense/grouped.py'
    prompt = 'tp8_grouped.py'
    emit_kernel(build, 'infinilm_tp_prompt_map', grouped, ((1,), (1,), (10, 1), (1,)), 4, 'map')
    emit_kernel(build, 'infinilm_tp_prompt_gate', prompt,
                ((2048, 1), (262144, 2048, 1), (1,), (1,), (1,), (64, 1)), 4, 'gate')
    emit_kernel(build, 'infinilm_tp_prompt_down', prompt,
                ((64, 1), (131072, 64, 1), (1,), (1,), (2048, 1)), 4, 'down', block_elements=8192)
    emit_kernel(build, 'infinilm_tp_prompt_sum', grouped,
                ((2048, 1), (10, 1), (10, 1), (2048, 1)), 4, 'sum')
    flags = []
    if args.direct_compiler:
        # Keep all original launchers and shared-expert BF16 rounding unchanged.
        # Use a separate compiler process and cache only for the new projections.
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join((str(args.direct_compiler.resolve()), env.get('PYTHONPATH', '')))
        env['NINETOOTHED_CACHE_DIR'] = str(args.output_dir.resolve() / 'direct-cache')
        subprocess.run([sys.executable, str(Path(__file__).with_name('tp8_direct.py')),
                        str(build.resolve())], env=env, check=True)
        flags.append('-DINFINILM_TP8_TILED_DIRECT')
        if args.direct_b16_only:
            flags.append('-DINFINILM_TP8_TILED_B16_ONLY')
    if args.biv150_profile:
        from biv150 import down16
        down16.build(build)
        flags.append('-DINFINILM_TP8_DOWN16')
        for header in build.glob('*.h'):
            shutil.copy2(header, args.output_dir / header.name)
    library = build / 'libinfinilm_nt_experts.so'
    sources = sorted(p for p in build.glob('*.cpp') if not p.name.endswith('.tmp.cpp'))
    assert sources and (build/'infinilm_moe_shared_gate.h').is_file()
    subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3', '-shared', '-fPIC',
        *flags, '-I'+str(build), '-I'+str(repo/'csrc/models/qwen3_next'), '-I'+str(sdk/'include'),
        *map(str, sources), str(Path(__file__).with_name('expert_bridge.cpp')),
        str(Path(__file__).with_name('tp_prompt_bridge.cpp')),
        '-L'+str(sdk/'lib64'), '-l:libcuda.so.1', '-lcudart', '-Wl,-z,defs',
        '-Wl,-soname,libinfinilm_nt_experts.so', '-o', str(library)], check=True)
    library.replace(args.output_dir / library.name)
