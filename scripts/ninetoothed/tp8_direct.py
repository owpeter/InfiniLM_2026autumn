"""BI-V150 routed TP8 GEMV. The shared-expert and grouped paths are unchanged."""
import sys
from pathlib import Path

import torch  # Load the CoreX runtime before importing Triton.
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed.compiler.passes import default_spec

import tp8


def gate_arrangement(x, w, ids, out):
    w = w.tile((1, 1, 256))
    w.dtype = w.dtype.squeeze((0, 1))
    out = out.tile((1, 4))
    out.dtype = out.dtype.squeeze(0)
    return x, w, ids, out


def gate_application(x, w, ids, out):
    pair = out.offsets(0)
    channels = out.offsets(1)
    lanes = w.offsets(2) % 256
    token = pair // ids.source.shape[1]
    slot = pair % ids.source.shape[1]
    expert = ids.source[token, slot]
    # Accumulate across all eight K tiles before the only cross-lane reduction.
    acc = ntl.zeros((4, 256), dtype=ntl.float32)
    if (expert >= 0) & (expert < w.source.shape[0]):
        for block in range(x.source.shape[1] // 256):
            keys = block * 256 + lanes
            xx = x.source[token, keys].to(ntl.float32)
            ww = w.source[expert, channels[:, None], keys[None, :]].to(ntl.float32)
            acc = acc + ww * xx[None, :]
    out = ntl.sum(acc, axis=1)


def down_arrangement(gate, w, ids, out):
    w = w.tile((1, 1, 64))
    w.dtype = w.dtype.squeeze((0, 1))
    out = out.tile((1, 128))
    out.dtype = out.dtype.squeeze(0)
    return gate, w, ids, out


def emit(output, name, args, layouts, warps):
    def premake():
        return args

    strides = {t.stride_string(i): v for t, dims in zip(args[2], layouts)
               for i, v in enumerate(dims)}
    passes = default_spec('triton').passes
    config = {'num_warps': warps, 'num_stages': 1, 'specialization_values': strides}
    ninetoothed.build(
        premake, (((), {}, config),), backend='triton', caller='cuda',
        kernel_name=name, output_dir=output, lazy=False,
        pipeline=(*passes[:-1], 'ssa.triton.indexed_recurrence', passes[-1]),
        pass_options={'ssa.triton.indexed_recurrence': {'max_block_elements': 8192}},
    )


if __name__ == '__main__':
    output = Path(sys.argv[1])
    emit(output, 'ix_g4k256w1f', (gate_arrangement, gate_application, tp8.premake('tp_gate')[2]),
         ((2048, 1), (262144, 2048, 1), (10, 1), (128, 1)), 1)
    emit(output, 'ix_d128k64w4', (down_arrangement, tp8.tp_down_application, tp8.premake('tp_down')[2]),
         ((128, 1), (131072, 64, 1), (10, 1), (2048, 1)), 4)
