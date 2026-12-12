"""Check and time the private prompt layout and frozen TP8 expert kernels."""
import argparse
import ctypes
import json
from concurrent.futures import ThreadPoolExecutor

import torch

from check_ix import experts


def align(x, a):
    return (x+a-1)//a*a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('library')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--sizes', type=int, nargs='+', default=[512, 16384])
    parser.add_argument('--all-rows', action='store_true')
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    torch.manual_seed(121212)
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream(device=args.device)
    torch.cuda.set_stream(stream)
    lib = ctypes.CDLL(args.library)
    fn, layout = lib.infinilm_nt_parallel_prompt, lib.infinilm_nt_prompt_layout
    for op, num in ((fn, 7), (layout, 2)):
        op.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64] + [ctypes.c_void_p]*num
        op.restype = ctypes.c_int

    def benchmark(op, argv):
        if args.repeats <= 0:
            return None
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record(stream)
        for _ in range(args.repeats):
            rc = op(*argv)
            assert rc == 0, rc
        stop.record(stream)
        stop.synchronize()
        return round(start.elapsed_time(stop)*1000/args.repeats, 2)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device='cuda')

    w13 = rand(512, 128, 2048).mul_(.02)
    w2 = rand(512, 2048, 64).mul_(.02)
    passed = 0
    for n in args.sizes:
        assert 64 < n <= 16384
        pairs = 10*n
        rows = align(pairs+512*15, 16)+16
        sorted_start = align(pairs, 4)
        expert_start = sorted_start+rows
        total_index = align(expert_start+rows//16, 4)+512
        elements = 2*align(total_index+1, 64)+rows*(64+2048)
        x, buf = rand(n, 2048), w13.new_full((elements+256,), 17)
        scratch = buf[128:-128]
        out = torch.empty_like(x)
        head = [args.device, stream.cuda_stream, n]
        cases = ('uniform', 'repeated', 'concentrated')
        for name in cases:
            ids = torch.rand(n, 512).topk(10).indices.int()
            if name == 'repeated':
                ids = ids[:32].repeat((n+31)//32, 1)[:n]
            if name == 'concentrated':
                ids = ids[0].repeat(n, 1)
            counts = torch.bincount(ids.flatten(), minlength=512)
            total = int(((counts+15)//16).sum())*16
            ids = ids.cuda()
            scores = torch.randn(n, 10, device='cuda').softmax(1)
            sample = torch.arange(n) if args.all_rows or n <= 512 else torch.linspace(0, n-1, 64).long()
            sample = sample.cuda()
            ref = experts(x[sample], w13, w2, ids[sample], scores[sample])
            tensors = (x, w13, w2, scores, ids, scratch, out)
            argv = head + [t.data_ptr() for t in tensors]
            for worker in (False, True):
                scratch.fill_(float('nan'))
                out.fill_(float('nan'))
                if worker:
                    with ThreadPoolExecutor(1) as pool:
                        rc = pool.submit(fn, *argv).result()
                else:
                    rc = fn(*argv)
                assert rc == 0, rc
                stream.synchronize()
                metadata = scratch[:2*(total_index+1)].view(torch.int32).cpu()
                pos = metadata[:pairs].long()
                assert int(metadata[total_index]) == total
                assert int(pos.min()) >= 0 and int(pos.max()) < total
                sorted_ids = metadata[sorted_start:sorted_start+total]
                assert int(sorted_ids.min()) >= 0 and int(sorted_ids.max()) < pairs
                torch.testing.assert_close(metadata[sorted_start+pos], torch.arange(pairs, dtype=torch.int32))
                torch.testing.assert_close(metadata[expert_start+pos//16], ids.flatten().cpu())
                assert bool((buf[:128] == 17).all()) and bool((buf[-128:] == 17).all())
                assert bool(torch.isfinite(out).all())
                actual = out[sample]
                torch.testing.assert_close(actual, ref, atol=.002, rtol=.02)
                error = float((actual.float()-ref.float()).abs().max())
                passed += 1
            elapsed = benchmark(fn, argv)
            layout_us = benchmark(layout, head+[ids.data_ptr(), scratch.data_ptr()])
            print(json.dumps(dict(n=n, case=name, total=total, scratch_bytes=2*elements,
                                  rows_checked=len(sample), max_abs=error, full_us=elapsed,
                                  layout_us=layout_us)), flush=True)
        del buf, scratch, tensors
    print(json.dumps(dict(passed=passed, device=args.device)), flush=True)


if __name__ == '__main__':
    main()
