"""Small-batch TP8 routed BF16 GEMVs with 64 local expert channels."""
import ninetoothed.language as ntl
from ninetoothed import Tensor


def gate_arrangement(x, w, ids, out):
    w = w.tile((1, 1, 256))
    w.dtype = w.dtype.squeeze((0, 1))
    out = out.tile((1, 16))
    out.dtype = out.dtype.squeeze(0)
    return x, w, ids, out


def gate_application(x, w, ids, out):
    pair = out.offsets(0)
    channels = out.offsets(1)
    lanes = w.offsets(2) % 256
    token = pair // ids.source.shape[1]
    slot = pair % ids.source.shape[1]
    expert = ids.source[token, slot]
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    if (expert >= 0) & (expert < w.source.shape[0]):
        for block in range(x.source.shape[1] // 256):
            keys = block * 256 + lanes
            xx = x.source[token, keys].to(ntl.float32)
            ww = w.source[expert, channels[:, None], keys[None, :]].to(ntl.float32)
            acc = acc + ntl.sum(ww * xx[None, :], axis=1)
    out = acc


def tp_down_arrangement(gate, w, ids, out):
    w = w.tile((1, 1, 64))
    w.dtype = w.dtype.squeeze((0, 1))
    out = out.tile((1, 16))
    out.dtype = out.dtype.squeeze(0)
    return gate, w, ids, out


def tp_down_application(gate, w, ids, out):
    pair = out.offsets(0)
    channels = out.offsets(1)
    keys = w.offsets(2) % 64
    expert = ids.source[pair // ids.source.shape[1], pair % ids.source.shape[1]]
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    if (expert >= 0) & (expert < w.source.shape[0]):
        g = gate.source[pair, keys].to(ntl.float32)
        u = gate.source[pair, 64 + keys].to(ntl.float32)
        act = (u * (g / (1.0 + ntl.exp(-g)))).to(ntl.bfloat16).to(ntl.float32)
        weights = w.source[expert, channels[:, None], keys[None, :]].to(ntl.float32)
        acc = ntl.sum(weights * act[None, :], axis=1)
    out = acc


def sum_arrangement(expert_out, weights, out):
    out = out.tile((1, 128))
    out.dtype = out.dtype.squeeze(0)
    return expert_out, weights, out


def sum_application(expert_out, weights, out):
    token = out.offsets(0)
    channels = out.offsets(1)
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for slot in range(weights.source.shape[1]):
        value = expert_out.source[token * weights.source.shape[1] + slot, channels].to(ntl.float32)
        weight = weights.source[token, slot]
        acc = acc + value * weight
    out = acc


def premake(kind):
    if kind == 'tp_gate':
        return gate_arrangement, gate_application, (
            Tensor(shape=(None, 2048), dtype='bfloat16'),
            Tensor(shape=(None, 128, 2048), dtype='bfloat16'), Tensor(2, dtype='int32'),
            Tensor(shape=(None, 128), dtype='bfloat16'))
    if kind == 'tp_down':
        return tp_down_arrangement, tp_down_application, (
            Tensor(shape=(None, 128), dtype='bfloat16'),
            Tensor(shape=(None, 2048, 64), dtype='bfloat16'), Tensor(2, dtype='int32'),
            Tensor(shape=(None, 2048), dtype='bfloat16'))
    if kind == 'sum':
        return sum_arrangement, sum_application, (
            Tensor(shape=(None, 2048), dtype='bfloat16'), Tensor(2, dtype='float32'),
            Tensor(shape=(None, 2048), dtype='bfloat16'))
    raise ValueError(kind)
