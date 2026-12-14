"""Paired TP8 expert down projection with BF16 rounding after SwiGLU."""
import ninetoothed
from ninetoothed import Tensor
from ninetoothed.compiler.passes import default_spec
import ninetoothed.language as ntl


def application(gate, w, ids, out):
    pair = out.offsets(0)
    channels = out.offsets(1)
    lanes = w.offsets(2) % w.shape[0]
    expert = ids.source[pair // 10, pair % 10]
    acc = ntl.zeros((w.shape[0], out.shape[0]), dtype=ntl.float32)
    if (expert >= 0) & (expert < 512):
        # Pair the low and high halves of K. Each iteration exposes two loads
        # and two independent SwiGLU values, reducing the loop trip count.
        for block in range(32 // w.shape[0]):
            lo = block * w.shape[0] + lanes
            hi = lo + 32
            wl = w.source[expert, channels[None, :], lo[:, None]].to(ntl.float32)
            wh = w.source[expert, channels[None, :], hi[:, None]].to(ntl.float32)
            gl = gate.source[pair, lo].to(ntl.float32)
            gh = gate.source[pair, hi].to(ntl.float32)
            ul = gate.source[pair, 64 + lo].to(ntl.float32)
            uh = gate.source[pair, 64 + hi].to(ntl.float32)
            al = (ul * (gl / (1.0 + ntl.exp(-gl)))).to(ntl.bfloat16).to(ntl.float32)
            ah = (uh * (gh / (1.0 + ntl.exp(-gh)))).to(ntl.bfloat16).to(ntl.float32)
            acc = acc + wl * al[:, None] + wh * ah[:, None]
    out = ntl.sum(acc, axis=0)


def premake():
    def arrangement(gate, w, ids, out):
        w = w.tile((1, 1, 16))
        w.dtype = w.dtype.squeeze((0, 1))
        out = out.tile((1, 128))
        out.dtype = out.dtype.squeeze(0)
        return gate, w, ids, out

    return arrangement, application, (
        Tensor(shape=(None, 128), dtype="bfloat16"),
        Tensor(shape=(512, 2048, 64), dtype="bfloat16"),
        Tensor(shape=(None, 10), dtype="int32"),
        Tensor(shape=(None, 2048), dtype="bfloat16"),
    )


def build(directory):
    layouts = ((128, 1), (131072, 64, 1), (10, 1), (2048, 1))
    args = premake()
    strides = {tensor.stride_string(i): value
               for tensor, dims in zip(args[2], layouts, strict=True)
               for i, value in enumerate(dims)}
    passes = default_spec("triton").passes
    config = dict(num_warps=2, num_stages=1, specialization_values=strides)
    ninetoothed.build(lambda: args, (((), {}, config),), backend="triton", caller="cuda",
                      kernel_name="ix_down4_nk_n128k16w2", output_dir=directory, lazy=False,
                      pipeline=(*passes[:-1], "ssa.triton.indexed_recurrence", passes[-1]))
