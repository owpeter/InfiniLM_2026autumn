"""Check measured one-token projections before binding a static TP8 dispatch."""
import hashlib
import json
import math
from statistics import median


SHAPES = ((672, 2048), (1536, 2048), (1544, 2048), (2048, 512), (18992, 2048))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.startswith("{")]
    if not rows or not rows[-1].get("complete"):
        raise ValueError(f"unfinished single-row probe {path}")
    return rows


def timing(row):
    samples = row["samples"]
    if (len(samples) != 9 or any(len(pair) != 2 or not all(math.isfinite(v) and v > 0 for v in pair)
                                 for pair in samples)):
        raise ValueError("invalid timing samples")
    for i, key in enumerate(("device", "host")):
        if median(pair[i] for pair in samples) != row[key]:
            raise ValueError("different median")


def projections(rows, deployed):
    """Check rotating and fixed weights twice each and require BF16 equality."""
    selected = {}
    for d, k in SHAPES:
        tag = f"dense_1_{d}_{k}"
        cases = [row for row in rows if row.get("case") == tag]
        [check] = [r for r in cases if "verified" in r]
        [final] = [r for r in cases if "best" in r]
        old = deployed.get(tag, "native")
        different = check["different"]
        if (check["deployed"] != old or different[old] != 0 or check["verified"] != 4 * len(different)
                or not all(type(v) is int and v >= 0 for v in different.values())):
            raise ValueError(f"verification count or baseline changed for {tag}")
        eligible = sorted(n for n, e in different.items() if e == 0 and n.startswith(f"ix5_row{d}_"))
        if eligible != check["eligible"]:
            raise ValueError(f"unverified tile for {tag}")
        runs = [r for r in cases if "times" in r]
        if [(r["repetition"], r["weights"]) for r in runs] != list(enumerate(
                ("resident", "rotating", "rotating", "resident"))):
            raise ValueError(f"incomplete four-way comparison for {tag}")
        for r in runs:
            if set(r["times"]) != set(different) or r["count"] != min(32, max(2, 33554432 // (d * k))):
                raise ValueError(f"probe inputs changed for {tag}")
            for entry in r["times"].values():
                timing(entry)
        gains = {}
        for key in eligible:
            ratios = [r["times"][old][kind] / r["times"][key][kind] for r in runs for kind in ("host", "device")]
            if min(ratios) >= .99:
                gains[key] = min(sum(ratios[i::2]) / 4 for i in range(2))
        best = max(gains, key=gains.get) if gains else None
        if best and gains[best] <= 1.035:
            best = None
        if final["best"] != best or final["gains"] != gains:
            raise ValueError(f"different one-row gain for {tag}")
        if best:
            selected[tag] = best
    if rows[-1]["selected"] != selected:
        raise ValueError("inconsistent one-row schedule")
    return selected


def routed(rows, deployed):
    base = [deployed["direct"], deployed["suffix"]]
    if rows[0]["base"] != base:
        raise ValueError("wrong reference for one-row experts")
    baseline = "|".join(base)
    checked = [r for r in rows if r.get("checked")]
    result = rows[-1]
    if (len(checked) != 8 or not 0 <= result["max_abs"] < .1 or any(r["rows"] != 1 for r in checked)
            or sorted({r["rejected_tile"] for r in rows if "rejected_tile" in r}) != result["rejected"]):
        raise ValueError("invalid one-row expert checks")

    def eligible(label):
        [row] = [r for r in rows if r.get("stage") == label]
        cold, hot = row["rotating"], row["reused"]
        if (set(cold) != set(hot) or baseline not in cold or
                any(not 0 < t < math.inf for table in (cold, hot) for t in table.values())):
            raise ValueError("invalid expert timings")
        for key in cold:
            for name in key.split("|"):
                if name in result["rejected"] or any(not 0 <= r["errors"][name] < .1 for r in checked):
                    raise ValueError("unverified expert")
        return cold, [k for k in cold if cold[k] <= 1.02 * cold[baseline] and hot[k] <= 1.02 * hot[baseline]]

    trials, allowed = eligible("mixes")
    cold, safe = eligible("final")
    if set(cold) != {baseline, *sorted(allowed, key=trials.get)[:4]}:
        raise ValueError("different finalists")
    winner = min(safe, key=cold.get)
    ratio = cold[baseline] / cold[winner]
    key = winner if ratio > 1.04 else baseline
    if result["winner"] != winner or result["ratio"] != ratio or result["activated"] != key.split("|"):
        raise ValueError("inconsistent expert winner")
    gate, mix = key.split("|")
    if key != baseline and (not gate.startswith("ix5_singlegate_")
                            or not mix.startswith(("ix5_singlemix_", "ix5_branchless_", "ix5_branchloop_"))):
        raise ValueError("wrong expert scratch layout")
    return {"direct": gate, "suffix": mix}


def override(reference, dense, expert, available, small, tuned):
    lib = (reference / "libinfinilm_nt_biv150.so").resolve(strict=True)
    link = json.loads(lib.with_name("link.json").read_text())
    if (not small or not tuned or small != link["small"] or tuned["gemv"] != link["tuned"]["gemv"]
            or sha(lib) != link["library"]):
        raise ValueError("different one-row reference")

    def manifest(name):
        return sha(available[name][0].parent / "manifest.json")

    if dense:
        rows = read(dense)
        if rows[0]["previous"] != link["library"] or rows[0]["ops"] != sha(reference / "libinfiniops.so"):
            raise ValueError("previous projection provider changed")
        new = projections(rows, small)
        if any(manifest(name) != rows[0]["manifest"] for name in new.values()):
            raise ValueError("different static projection manifest")
        small.update(new)
    if expert:
        rows = read(expert)
        old = tuned["gemv"]
        if any(manifest(name) != rows[0]["original"] for name in old.values()):
            raise ValueError("different direct expert reference")
        new = routed(rows, old)
        if new != old and any(manifest(name) != rows[0]["probes"] for name in new.values()):
            raise ValueError("different single expert manifest")
        tuned["gemv"] = new
