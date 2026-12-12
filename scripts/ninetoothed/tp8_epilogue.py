"""Materialize the shared expert BF16 product before adding the routed output.

CoreX 5.0 can contract a BF16 round trip into a float multiply-add. Use the
destination as the intermediate buffer to preserve the two rounding steps.
"""
import ninetoothed.language as ntl
from ninetoothed import Tensor


def gate_arrangement(shared, gate, out):
    out = out.tile((1, 256))
    out.dtype = out.dtype.squeeze(0)
    return shared, gate, out


def gate_application(shared, gate, out):
    row = out.offsets(0)
    col = out.offsets(1)
    x = gate.source[row, 0].to(ntl.float32)
    factor = (1.0 / (1.0 + ntl.exp(-x))).to(ntl.bfloat16).to(ntl.float32)
    out = shared.source[row, col].to(ntl.float32) * factor


def add_arrangement(routed, out):
    out = out.tile((1, 256))
    out.dtype = out.dtype.squeeze(0)
    return routed, out


def add_application(routed, out):
    row = out.offsets(0)
    col = out.offsets(1)
    out = routed.source[row, col].to(ntl.float32) + out.source[row, col].to(ntl.float32)


def premake(kind):
    if kind == 'gate':
        return gate_arrangement, gate_application, tuple(Tensor(2, dtype='bfloat16') for _ in range(3))
    if kind == 'add':
        return add_arrangement, add_application, tuple(Tensor(2, dtype='bfloat16') for _ in range(2))
    raise ValueError(kind)
