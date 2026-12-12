"""Grouped TP8 projections with one BF16 SwiGLU activation per routed row."""
import ninetoothed.language as ntl
from ninetoothed import Tensor


def gate_arrangement(x, weight, sorted_ids, experts, total, activated):
    weight = weight.tile((1, 1, 64))
    weight.dtype = weight.dtype.squeeze((0, 1))
    return x, weight, sorted_ids, experts, total, activated.tile((16, 64))


def gate_application(x, weight, sorted_ids, experts, total, activated):
    rows = activated.offsets(0)
    columns = activated.offsets(1)
    lanes = weight.offsets(2) % 64
    start = ntl.min(rows, axis=0)
    expert = experts.source[start // 16]
    gate = ntl.zeros(activated.shape, dtype=ntl.float32)
    up = ntl.zeros(activated.shape, dtype=ntl.float32)
    if (start < total.source[0]) & (expert >= 0) & (expert < weight.source.shape[0]):
        tokens = sorted_ids.source[rows] // 10
        for block in range(x.source.shape[1] // 64):
            keys = block * 64 + lanes
            hidden = x.source[tokens[:, None], keys[None, :]]
            gate = gate + ntl.dot(hidden, weight.source[expert, columns[None, :], keys[:, None]])
            up = up + ntl.dot(hidden, weight.source[expert, columns[None, :] + 64, keys[:, None]])
    gate_bf = gate.to(ntl.bfloat16).to(ntl.float32)
    up_bf = up.to(ntl.bfloat16).to(ntl.float32)
    activated = up_bf * (gate_bf / (1.0 + ntl.exp(-gate_bf)))


def down_arrangement(activated, weight, experts, total, output):
    weight = weight.tile((1, 1, 64))
    weight.dtype = weight.dtype.squeeze((0, 1))
    return activated, weight, experts, total, output.tile((16, 64))


def down_application(activated, weight, experts, total, output):
    rows = output.offsets(0)
    columns = output.offsets(1)
    keys = weight.offsets(2) % 64
    start = ntl.min(rows, axis=0)
    expert = experts.source[start // 16]
    value = ntl.zeros(output.shape, dtype=ntl.float32)
    if (start < total.source[0]) & (expert >= 0) & (expert < weight.source.shape[0]):
        lhs = activated.source[rows[:, None], keys[None, :]]
        rhs = weight.source[expert, columns[None, :], keys[:, None]]
        value = ntl.dot(lhs, rhs)
    output = value


def premake(kind):
    aligned_ids = Tensor(1, dtype='int32')
    experts = Tensor(1, dtype='int32')
    total = Tensor(1, dtype='int32')
    hidden = Tensor(shape=(None, 2048), dtype='bfloat16')
    activated = Tensor(shape=(None, 64), dtype='bfloat16')
    if kind == 'gate':
        weight = Tensor(shape=(512, 128, 2048), dtype='bfloat16')
        return gate_arrangement, gate_application, (hidden, weight, aligned_ids, experts, total, activated)
    if kind == 'down':
        weight = Tensor(shape=(512, 2048, 64), dtype='bfloat16')
        return down_arrangement, down_application, (activated, weight, experts, total, hidden)
    raise ValueError(kind)
