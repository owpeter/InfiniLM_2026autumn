"""Decode top-k routing and shared-expert activation from one projected row."""
import ninetoothed.language as ntl
from ninetoothed import Tensor


def arrangement(packed, experts, activated, shared_logit, weights):
    packed = packed.tile((1, 512))
    packed.dtype = packed.dtype.squeeze(0)
    activated = activated.tile((1, 64))
    activated.dtype = activated.dtype.squeeze(0)
    weights = weights.tile((1, 16))
    weights.dtype = weights.dtype.squeeze(0)
    return packed, experts, activated, shared_logit, weights


def application(packed, experts, activated, shared_logit, weights):
    token = weights.offsets(0)
    lanes = packed.offsets(1) % 512
    ranks = weights.offsets(1)
    logits = packed.source[token, lanes].to(ntl.float32)
    probabilities = ntl.exp(logits - ntl.max(logits, axis=0))
    probabilities = probabilities / ntl.sum(probabilities, axis=0)
    probabilities = ntl.where((probabilities == probabilities) &
                              (probabilities <= 3.402823466e38), probabilities, 0.0)
    selected = ntl.zeros(weights.shape, dtype=ntl.float32)
    for rank in range(10):
        best = ntl.max(probabilities, axis=0)
        expert = ntl.min(ntl.where(probabilities == best, lanes, 2147483647), axis=0)
        experts.source[token, rank] = expert
        selected = ntl.where(ranks == rank, best, selected)
        probabilities = ntl.where(lanes == expert, -1.0, probabilities)
    denominator = ntl.sum(selected, axis=0)
    channels = activated.offsets(1) % 64
    gate = packed.source[token, 512 + channels].to(ntl.float32)
    up = packed.source[token, 576 + channels].to(ntl.float32)
    activated.source[token, channels] = up * (gate * (1.0 / (1.0 + ntl.exp(-gate))))
    shared_logit.source[token, 0] = packed.source[token, 640]
    weights = selected / ntl.where(denominator > 0, denominator, 1.0)


def premake():
    return arrangement, application, (Tensor(2, dtype='bfloat16'),
        Tensor(shape=(None, 10), dtype='int32'), Tensor(shape=(None, 64), dtype='bfloat16'),
        Tensor(shape=(None, 1), dtype='bfloat16'), Tensor(shape=(None, 10), dtype='float32'))
