"""Check TP8 BF16 expert, shared, and DeltaNet kernels against independent references."""
import argparse
import ctypes
import json
from concurrent.futures import ThreadPoolExecutor

import torch


def metadata(ids):
    """Group the token-expert pairs on CPU and pad each group to 16 rows."""
    pairs = ids.numel()
    bound = pairs + 513 * 15
    rows = (bound + 15) // 16 * 16
    sorted_ids = torch.full(((bound + 3) // 4 * 4,), pairs, dtype=torch.int32)
    experts = torch.full((rows // 16,), -1, dtype=torch.int32)
    groups = [[] for _ in range(512)]
    for pair, expert in enumerate(ids.cpu().flatten().tolist()):
        groups[expert].append(pair)
    cursor = 0
    for expert, entries in enumerate(groups):
        if not entries:
            continue
        n = len(entries)
        sorted_ids[cursor:cursor+n] = torch.tensor(entries, dtype=torch.int32)
        blocks = (n + 15) // 16
        experts[cursor // 16:cursor // 16 + blocks] = expert
        cursor += blocks * 16
    assert cursor <= rows
    total = torch.tensor([cursor], dtype=torch.int32)
    elements = 2 * (pairs + (bound + 255) // 256 * 256) + rows * (64 + 2048)
    return [a.to(ids.device) for a in (sorted_ids, experts, total)], elements


def experts(x, w13, w2, ids, scores):
    # Keep temporary weight gathers bounded even for N=1024.
    out = torch.empty((ids.numel(), 2048), dtype=x.dtype, device=x.device)
    flat = ids.flatten().long()
    hidden = x.repeat_interleave(10, dim=0).float().unsqueeze(-1)
    for lo in range(0, ids.numel(), 128):
        region = slice(lo, lo + 128)
        ids_chunk = flat[region]
        pair = torch.bmm(w13[ids_chunk].float(), hidden[region]).bfloat16()
        gate, up = pair.float().chunk(2, dim=1)
        act = (torch.nn.functional.silu(gate) * up).bfloat16().float()
        out[region] = torch.bmm(w2[ids_chunk].float(), act).squeeze(-1).bfloat16()
    return (out.float().view(-1, 10, 2048) * scores[..., None]).sum(1).bfloat16()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    torch.manual_seed(121208)
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream(device=args.device)
    torch.cuda.set_stream(stream)
    lib = ctypes.CDLL(args.library)
    result = []

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device='cuda')

    def check(name, n, tensors, outputs, worker, eps=None):
        fn = getattr(lib, 'infinilm_nt_' + name)
        fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64] + (
            [ctypes.c_float] if eps is not None else []) + [ctypes.c_void_p] * len(tensors)
        fn.restype = ctypes.c_int
        argv = [args.device, stream.cuda_stream, n]
        if eps is not None:
            argv.append(eps)
        argv.extend(t.data_ptr() for t in tensors)
        for actual, _, _, _ in outputs:
            actual.fill_(float('nan') if actual.is_floating_point() else -1)
        if worker:
            with ThreadPoolExecutor(1) as pool:
                rc = pool.submit(fn, *argv).result()
        else:
            rc = fn(*argv)
        assert rc == 0, (name, rc)
        stream.synchronize()
        errors = []
        for actual, ref, atol, rtol in outputs:
            torch.testing.assert_close(actual, ref, atol=atol, rtol=rtol)
            errors.append(float((actual.float() - ref.float()).abs().max()))
        result.append(dict(op=name, n=n, worker=worker, max_abs=errors))
        print(json.dumps(result[-1]), flush=True)

    for n in (1, 16):
        packed = rand(n, 672)
        if n == 16:
            packed[0, :512] = 0
        ids = torch.empty((n, 10), dtype=torch.int32, device='cuda')
        act, logit, scores = rand(n, 64), rand(n, 1), torch.empty_like(ids, dtype=torch.float32)
        logits = packed[:, :512].float()
        ref_ids = torch.argsort(logits, descending=True, stable=True)[:, :10]
        ref_scores = torch.softmax(logits.gather(1, ref_ids), dim=1)
        ref_act = (torch.nn.functional.silu(packed[:, 512:576].float()) * packed[:, 576:640].float()).bfloat16()
        routed, shared, out = (rand(n, 2048) for _ in range(3))
        x, z, weight, norm = rand(4*n, 128), rand(4*n, 128), rand(128), rand(4*n, 128)
        eps = 1e-6
        ref_norm = (x.float() * weight.float() * torch.rsqrt(x.float().square().mean(1, keepdim=True) + eps)).bfloat16()
        ref_norm = ref_norm * torch.nn.functional.silu(z.float()).bfloat16()
        for worker in (False, True):
            check("shared_router", n, [packed, ids, act, logit, scores], [
                (ids, ref_ids.int(), 0, 0), (act, ref_act, 1e-5, .008),
                (logit, packed[:, 640:641], 0, 0), (scores, ref_scores, 1e-6, 1e-5)], worker)
            ref = routed + (shared * logit.float().sigmoid().bfloat16())
            check("expert_epilogue", n, [routed, shared, logit, out], [(out, ref, .002, .02)], worker)
            check("delta_norm", n*4, [x, z, weight, norm], [(norm, ref_norm, .002, .02)], worker, eps)

    w13 = rand(512, 128, 2048).mul_(.02)
    w2 = rand(512, 2048, 64).mul_(.02)
    for n in ((1, 2, 16, 32, 64, 65, 127, 257, 512, 1023, 1024) if args.full else (1, 16, 32, 65, 512, 1024)):
        for concentrated in ((False, True) if args.full else (False,)):
            x = rand(n, 2048)
            ids = torch.rand(n, 512).topk(10).indices.int().cuda()
            if concentrated:
                ids[:] = ids[0].clone()
            scores = torch.randn(n, 10, device='cuda').softmax(1)
            ref = experts(x, w13, w2, ids, scores)
            if n <= 64:
                name, data, size = "tp_experts", [ids], n * 10 * (128 + 2048)
            else:
                name = "tp_grouped"
                data, size = metadata(ids)
            buf = x.new_full((size + 256,), 17)
            scratch, out = buf[128:-128], torch.empty_like(x)
            for worker in (False, True):
                scratch.fill_(float('nan'))
                check(name, n, [x, w13, w2, scores, *data, scratch, out], [(out, ref, .002, .02)], worker)
                assert bool((buf[:128] == 17).all()) and bool((buf[-128:] == 17).all())
                if name == "tp_grouped":
                    pos = scratch[:2*ids.numel()].view(torch.int32)
                    assert bool(((pos >= 0) & (pos < int(data[2].item()))).all())
                    torch.testing.assert_close(data[0][pos.long()], torch.arange(ids.numel(), dtype=torch.int32, device='cuda'))
    print(json.dumps(dict(passed=len(result), device=args.device)))


if __name__ == '__main__':
    main()
