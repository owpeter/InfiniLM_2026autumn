"""Independent replay of the TP8 prompt timing and numeric acceptance tests."""
from collections import Counter, defaultdict
import math
from statistics import median


# Key -> inclusive (min requests, max requests, min average length, max average length).
# A separate bound on the longest request protects highly skewed batches.
RAGGED = {
    "one_33_63": (1, 1, 33, 63),
    "one_64_127": (1, 1, 64, 127),
    "one_128_255": (1, 1, 128, 255),
    "one_256_511": (1, 1, 256, 511),
    "one_512_1040": (1, 1, 512, 1040),
    "many_2_4": (2, 4, 64, 282),
    "many_5_8": (5, 8, 64, 282),
    "many_9_16": (9, 16, 64, 282),
}
PROJECTION = {
    "short": (1, 1, 32, 127),
    "mid": (1, 1, 128, 511),
    "long": (1, 1, 512, 1039),
    "packed": (16, 16, 32, 256),
    "wide": (16, 16, 512, 1024),
}


def ragged_samples():
    for tag, (low, high, start, stop) in RAGGED.items():
        if high == 1:
            for length in (start, start + (stop - start) // 3, stop - 7, stop):
                yield tag, (length,)
        else:
            for n in sorted({low, (low + high) // 2, high}):
                for size in (64, 117, 258):
                    yield tag, (size, *(size + (23 * i + 7) % 25 for i in range(1, n)))
                yield tag, (515, *(65 + 2 * i for i in range(1, n)))


def projection_samples():
    for group, sizes in (("short", (32, 65, 91, 127)), ("mid", (128, 177, 256, 339, 511)),
                         ("long", (512, 767, 1024, 1039))):
        for n in sizes:
            yield group, (n,)
    for length in (32, 64, 103, 129, 192, 256):
        yield "packed", (length,) * 16 if length in (32, 256) else tuple(range(length, length + 16))
    for length in (512, 768, 1024):
        yield "wide", (length,) * 16


def _timings(entries, rounds):
    for name, entry in entries.items():
        samples = entry["samples"]
        if (len(samples) != rounds
                or any(len(pair) != 2 or not all(math.isfinite(t) and t > 0 for t in pair) for pair in samples)
                or any(median(pair[i] for pair in samples) != entry[k] for i, k in enumerate(("device", "host")))):
            raise ValueError(f"invalid samples for {name}")
    return {k: entry["device"] for k, entry in entries.items()}


def verified_prompts(records, group):
    """Reject missing trials, wrong reference methods, failed tiles and incomplete intervals."""
    multi = group == "ragged"
    if not multi and group != "prompt_delta":
        raise ValueError(group)
    trials = list(ragged_samples() if multi else projection_samples())
    samples = [r for r in records if "case" in r]
    if [(r["case"], tuple(r["lengths"])) for r in samples] != trials or not all(r["checked"] for r in samples):
        raise ValueError("missing prompt timing or incorrect input group")
    if not records[-1].get("complete"):
        raise ValueError("missing prompt timing summary")
    failed = {tuple(r["failed"]) for r in records if "failed" in r}
    factors, pairs = {}, {}
    candidates = defaultdict(dict)
    if multi:
        edges = Counter((tuple(r["edge"]), r["same"], r["pattern"]) for r in records if r.get("checked") and "edge" in r)
        expected = Counter((shape, True, "random") for shape in (
            (1,), (15, 1), (17, 0, 15, 1), (0, 0, 31, 0, 2, 0), (32, 16, 33),
            (1,) * 16, tuple(range(1, 17)), (1039,)))
        expected.update(((17, 42, 67, 129), False, pattern)
                        for pattern in ("slow", "fast", "keys", "identical", "off", "random"))
        if edges != expected or failed != {(a, b) for a, b, _ in records[-1]["rejected"]}:
            raise ValueError("incomplete ragged edge coverage or rejection set")
    else:
        expected = [(1,), (2,), (3,), (4,), (0, 1, 8, 1, 0), (4, 0, 3, 8, 0, 8),
                    (33,), (2, 3, 13, 5), (1,) * 16, tuple(range(1, 17)), (127,)]
        edges = [tuple(r["edges"]) for r in records if "edges" in r and r.get("checked") and r.get("both")]
        if edges != expected or failed:
            raise ValueError("missing packed projection edge checks")
        for r in records:
            if "chosen" not in r:
                continue
            best = []
            for key, count in (("conv", 18), ("finish", 8)):
                choices = _timings(r[key], 5)
                if len(choices) != count:
                    raise ValueError("incomplete packed projection search")
                best.append(min(choices, key=choices.get))
            if r["pair"] != best or r["chosen"] in pairs:
                raise ValueError("wrong packed projection choice")
            pairs[r["chosen"]] = best

    for r in samples:
        tag = r["case"]
        timings = _timings(r["measured"], 7)
        if multi:
            prep = _timings(r["prep"], 5)
            if len(prep) != 3:
                raise ValueError("incomplete ragged setup")
            factor = factors.setdefault(tag, min(prep, key=prep.get))
            base = {"native"} if len(r["lengths"]) > 1 else {"native", "staged1", "staged2"}
            old = min(sorted(base), key=timings.get)
            runs = [k for k in timings if k not in base]
            if (len(runs) != 7 or factor not in prep or r["factor"] != factor or r["current"] != old
                    or any(not name.startswith("ix5_drun_") for name in runs)):
                raise ValueError("inconsistent ragged setup or reference")
            values = {(factor, key): timings[old] / timings[key] for key in runs if (factor, key) not in failed}
        else:
            if r["pair"] != pairs[tag] or set(timings) != {"native", "packed"}:
                raise ValueError("inconsistent packed comparison")
            values = {tuple(pairs[tag]): timings["native"] / timings["packed"]}
        minima = candidates[tag]
        if minima and values.keys() != minima.keys():
            raise ValueError("inconsistent prompt kernel set")
        for key, value in values.items():
            minima[key] = min(minima.get(key, value), value)

    accepted = {}
    for tag, ratios in candidates.items():
        if ratios:
            winner = max(ratios, key=ratios.get)
            if ratios[winner] > 1.05:
                accepted[tag] = list(winner)
    if records[-1][group] != accepted:
        raise ValueError("invalid prompt acceptance")
    return accepted
