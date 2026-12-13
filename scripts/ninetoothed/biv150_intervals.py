"""Verified single-request DeltaNet and residual RMSNorm length intervals."""
import math
from statistics import median


def intervals():
    # Cover both edges plus odd, even, power-of-two and unaligned interiors.
    return {
        "32_127": (32, 33, 47, 64, 65, 88, 96, 113, 126, 127),
        "128_511": (128, 129, 143, 160, 191, 225, 255, 256, 257, 320, 384, 459, 510, 511),
        "512_2048": (512, 513, 575, 768, 881, 1023, 1024, 1025, 1344, 1537, 1792, 2047, 2048),
    }


def interval_lengths():
    return [n for lengths in intervals().values() for n in lengths]


def select_intervals(kind, records):
    """Return only a common winning implementation at every sampled length."""
    if kind not in ("norm_range", "stage_range"):
        raise ValueError("unknown interval kind")
    rows = {}
    for row in records:
        n = row["rows"]
        if n in rows or row.get("checked") is not True:
            raise ValueError(f"duplicate or unverified interval sample {n}")
        times = {}
        for key, entry in row["measurements"].items():
            trials = entry["samples"]
            if (len(trials) < 5 or any(len(pair) != 2 or not all(math.isfinite(t) and t > 0 for t in pair)
                                       for pair in trials)
                    or any(median(pair[i] for pair in trials) != entry[clock]
                           for i, clock in enumerate(("device", "host")))):
                raise ValueError(f"invalid median or samples at {n} for {key}")
            times[key] = entry["device"]
        if "native" not in times or len(times) < 2:
            raise ValueError("no comparison")
        if kind == "stage_range" and row["prep"] != "ix5_dprep_1_1":
            raise ValueError("changing preparation introduces incomparable scan times")
        rows[n] = times
    if sorted(rows) != interval_lengths():
        raise ValueError("incomplete length range")
    selected = {}
    for tag, lengths in intervals().items():
        names = set(rows[lengths[0]]) - {"native"}
        gains = {}
        for name in sorted(names):
            ratios = [rows[n]["native"] / rows[n][name] for n in lengths]
            if min(ratios) > 1.05:
                gains[name] = len(lengths) / sum(1.0 / r for r in ratios)
        if gains:
            best = max(gains, key=gains.get)
            selected[tag] = ["ix5_dprep_1_1", best] if kind == "stage_range" else best
    return selected
