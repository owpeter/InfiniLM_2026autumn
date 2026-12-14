"""Recompute the BI-V150 comparison from the aggregate log fields. No GPU required."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re


PATTERN = re.compile(
    r"Generation completed in ([\d.]+) ms\s+"
    r"Batchsize=(\d+)\s+Per_Batch_Input_Len=(\d+)\s+Per_Batch_New_Tokens=(\d+)\s+"
    r"Prefill TTFT: ([\d.]+) ms\s+Throughput: ([\d.]+) tok/s\s+"
    r"Decode\s+Avg ITL: ([\d.]+) ms\s+Throughput: ([\d.]+) tok/s"
)
EXPECTED = {(b, i, o) for b in (1, 16) for i in (32, 1024) for o in (32, 1024)}


def parallel_config(log):
    matches = set(re.findall(r"^MoE EP backend: (\w+)\s+TP=(\d+)\s+DP=(\d+)\s+EP=(\d+)", log, re.M))
    if len(matches) != 1:
        raise ValueError(f"Expected one effective expert-parallel configuration, found {matches}")
    backend, tp, dp, ep = matches.pop()
    return dict(backend=backend, tp=int(tp), dp=int(dp), ep=int(ep))


def check_phase_timings(shape, data):
    """Cross-check rounded timings against the two independent throughput fields."""
    b, i, o = shape
    epsilon = Decimal('0.005')
    for tokens, steps, time_key, rate_key in (
            (b * i, 1, 'ttft_ms', 'prefill_tps'),
            (b * (o - 1), o - 1, 'itl_ms', 'decode_tps')):
        duration, rate = data[time_key], data[rate_key]
        if min(duration, rate) <= 0 or not (
                (duration - epsilon) * steps * (rate - epsilon) <= tokens * 1000
                <= (duration + epsilon) * steps * (rate + epsilon)):
            raise ValueError(f'Inconsistent token count or {rate_key}: {shape}')
    reconstructed = data['ttft_ms'] + (o - 1) * data['itl_ms']
    if abs(reconstructed - data['elapsed_ms']) > epsilon * (o + 1):
        raise ValueError(f'Generation time does not agree with phase timings: {shape}')


def gate(reference, candidate):
    for run in (reference, candidate):
        if (run.get("subjects") != 57 or run.get("total") != 14042 or
                type(run.get("correct")) is not int or not 0 <= run["correct"] <= 14042):
            raise ValueError("requires all 57 subjects and the complete MMLU test split")
    change = candidate["correct"] - reference["correct"]
    if 100 * abs(change) > 14042:
        raise ValueError(f"MMLU gate failed: signed change of {change} answers")
    return 100 * Decimal(change) / 14042


def parse_bench(text, batch):
    if (parallel_config(text) != dict(backend="disabled", tp=8, dp=1, ep=1)
            or text.count("warmup done") != 1 or text.count("'data_type': 'bfloat16'") != 4):
        raise ValueError("unexpected TP, EP, warmup or dtype")
    matches = PATTERN.findall(text)
    totals = re.findall(r"^total_time: ([\d.]+) ms\s*$", text, re.M)
    if len(matches) != 4 or len(totals) != 4:
        raise ValueError("expected one batch with four benchmark points")
    rows = []
    for values, total in zip(matches, totals, strict=True):
        elapsed, b, i, o, ttft, prefill, itl, decode = values
        if int(b) != batch:
            raise ValueError("batch size changed")
        rows.append(dict(shape=[batch, int(i), int(o)], elapsed_ms=elapsed, ttft_ms=ttft,
                         prefill_tps=prefill, itl_ms=itl, decode_tps=decode, total_ms=total))
    return rows


def points(run):
    data = {}
    for row in run["points"]:
        shape = tuple(row["shape"])
        if shape not in EXPECTED or shape in data or any(type(n) is not int for n in shape):
            raise ValueError(f"invalid or duplicate point {shape}")
        fields = {k: Decimal(row[k]) for k in (
            "total_ms", "elapsed_ms", "ttft_ms", "itl_ms", "prefill_tps", "decode_tps")}
        if any(not value.is_finite() or value <= 0 for value in fields.values()):
            raise ValueError("times and throughput must be finite and positive")
        check_phase_timings(shape, fields)
        data[shape] = fields
    if set(data) != EXPECTED:
        raise ValueError("incomplete eight-point matrix")
    return data


def stage_score(ratio):
    return min(Decimal(10), max(Decimal(-10), (ratio - 1) * 10))


def compare(pair):
    a, b = pair["reference"], pair["candidate"]
    delta = gate(a, b)
    base, opt = points(a), points(b)
    total = [sum(p["total_ms"] for p in side.values()) for side in (base, opt)]
    latencies, rates = {}, {}
    for shape in sorted(EXPECTED):
        latencies[shape] = base[shape]["total_ms"] / opt[shape]["total_ms"]
        rates[shape] = [opt[shape][k] / base[shape][k] for k in ("prefill_tps", "decode_tps")]
    ratios = [r for steps in rates.values() for r in steps]
    score = sum(map(stage_score, ratios)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return dict(reference_ms=str(total[0]), candidate_ms=str(total[1]),
                speedup=str(total[0] / total[1]), latency_reduction_pct=str(100 * (1 - total[1] / total[0])),
                minimum=str(min(latencies.values())), points_over_10x=sum(x > 10 for x in latencies.values()),
                signed_delta_pp=str(delta), phase_regressions=sum(r < 1 for r in ratios),
                compatibility_score=str(score))


def tables(pair):
    result = compare(pair)
    before, after = (points(pair[k]) for k in ("reference", "candidate"))
    latency = ["| B | I | O | 对照 ms | 优化 ms | 倍数 | TTFT ms 对照 → 优化 | ITL ms 对照 → 优化 |",
               "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rates = ["| B | I | O | Prefill 对照 → 优化 | 变化 | 分 | Decode 对照 → 优化 | 变化 | 分 | 测试点得分 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for shape in sorted(EXPECTED):
        a, b = before[shape], after[shape]
        ratio = a["total_ms"] / b["total_ms"]
        head = "| " + " | ".join(map(str, shape)) + " |"
        latency.append(head + f" {a['total_ms']:.2f} | {b['total_ms']:.2f} | {ratio:.4f}× |"
                       + f" {a['ttft_ms']:.2f} → {b['ttft_ms']:.2f} | {a['itl_ms']:.2f} → {b['itl_ms']:.2f} |")
        row = head
        score = Decimal(0)
        for field in ("prefill_tps", "decode_tps"):
            r = b[field] / a[field]
            value = stage_score(r)
            score += value
            displayed = value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            row += f" {a[field]:.2f} → {b[field]:.2f} | {(r - 1) * 100:+.2f}% | {displayed} |"
        rates.append(row + f" {score.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)} |")
    return "\n".join(latency) + "\n\n" + "\n".join(rates) + "\n\n" + (
        f"按天数兼容对照折算 {result['compatibility_score']} / 160，"
        f"16 个阶段中有 {result['phase_regressions']} 个低于对照。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    raw = json.loads(args.results.read_text(encoding="utf-8"))
    print(tables(raw) if args.markdown else json.dumps(compare(raw), indent=2))
