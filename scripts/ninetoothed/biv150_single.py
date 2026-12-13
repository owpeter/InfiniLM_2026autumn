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


def timing(row, rounds=9):
    samples = row["samples"]
    if (len(samples) != rounds or any(len(pair) != 2 or not all(math.isfinite(v) and v > 0 for v in pair)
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


def head_statistics(rows, *, previous, probes, driver):
    """Select a single-request head pair only after state and output bit checks."""
    if (len(rows) != 34 or not rows[-1].get("complete") or rows[-1].get("paired_cases") != 24
            or rows[0].get("previous") != previous or rows[0].get("probes") != probes
            or rows[0].get("driver") != driver):
        raise ValueError("incomplete or changed head statistics profile")
    # Multi-request sharing has a different rounding profile and is not linked here.
    trials = [v for v in rows if v.get("n") == 1]
    if len(trials) != 16:
        raise ValueError("missing one-request trials")
    variants = {f"{span}_{width}" for span in (64, 128) for width in (1, 2, 4, 8, 16, 32)} | {"previous"}
    exact = variants.copy()
    for i, row in enumerate(trials[:12]):
        if (row["seed"] != i // 2 or row["inplace"] is not bool(i % 2)
                or set(row["checked"]) != variants):
            raise ValueError("incomplete temporal and recurrent pool cases")
        for key, check in row["checked"].items():
            if check["exact"] is not True:
                exact.discard(key)
            elif check["delta"] != [0.] * 7:
                raise ValueError("nonzero history, gate, recurrent or output delta")
    selected = trials[-1]["selected"]
    if ("previous" not in exact or trials[-1]["exact"] != sorted(exact)
            or selected not in exact or selected == "previous" or selected != rows[-1]["selected"]["1"]):
        raise ValueError("head pair did not preserve all state and result bits")
    rates = {k: float("inf") for k in variants}
    for row, expected in zip(trials[12:15], ((1, True), (16, False), (16, True))):
        data = row["results"]
        if (row["copies"], row["inplace"]) != expected or set(data) != variants:
            raise ValueError("unexpected head measurement")
        for key, result in data.items():
            timing(result)
            for clock in ("host", "device"):
                rates[key] = min(rates[key], data["previous"][clock] / result[clock])
    if (trials[-1]["worst"] != rates or rates[selected] != max(rates[k] for k in exact)
            or rates[selected] < 1.04):
        raise ValueError("mismatched head improvement")
    span, width = selected.split("_")
    return {"headconv": f"ix5_headconv1_{span}_1", "headstep": f"ix5_headstep1_{width}_1"}


def checked_heads(log, reference, driver, available, tuned):
    library = (reference / "libinfinilm_nt_biv150.so").resolve(strict=True)
    current = json.loads(library.with_name("link.json").read_text())
    if (current["library"] != sha(library) or current["tiles"]["delta"] != "128_1"
            or tuned.get("step") != current["tuned"]["step"] or tuned["step"].get("1") != "ix5_rstep_1_1"):
        raise ValueError("changed step or convolution reference")
    manifests = {sha(folder.parent / "manifest.json") for key, (folder, _) in available.items()
                 if key.startswith(("ix5_headconv1_", "ix5_headstep1_"))}
    if len(manifests) != 1:
        raise ValueError("expected paired head kernels from one build")
    return head_statistics(read(log), previous=current["library"], probes=manifests.pop(), driver=sha(driver))


def stream_projection(rows, *, deployed, previous, probes, driver):
    """Require exact recurrent state, both scalar gates and independently timed hot/cold gains."""
    if len(rows) != 37:
        raise ValueError("expected 32 state checks, three timings and two receipts")
    first, last = rows[0], rows[-1]
    identity = dict(deployed=deployed, previous=previous, probes=probes, driver=driver)
    if (not last.get("complete") or last.get("checked") != 32 or last.get("single_warp") is not True
            or not driver or deployed != "ix5_row1544_11024_1"
            or any(item.get(k) != v for k, v in identity.items() for item in (first, last))):
        raise ValueError("stream profile differs from the deployed one-row projection")
    kernels = set(first["kernels"])
    allowed = {f"ix5_statev_{m * 10000 + k}_1" for m in (1, 2, 4) for k in (512, 1024, 2048)}
    if not kernels or not kernels <= allowed or len(kernels) != len(first["kernels"]):
        raise ValueError("unknown or nonlocal history update")
    all_names = kernels | {"previous"}
    valid = all_names.copy()
    for i, item in enumerate(rows[1:33]):
        same = bool(i % 2)
        checks = item["checked"]
        if (item["seed"] != i // 2 or item["inplace"] is not same or set(checks) != all_names
                or item["repetitions"] != (12 if same else 1)):
            raise ValueError("missing state alias or repeated history check")
        for name, result in checks.items():
            if result["exact_projection"] is not True or result["exact_bits"] is not True:
                valid.discard(name)
            elif result["max_abs"] != [0.] * 5:
                raise ValueError("inconsistent bitwise history report")
    if "previous" not in valid or len(valid) < 2:
        raise ValueError("no exact stream candidate")
    cases = [(1, True), (16, False), (16, True)]
    rates = {k: float("inf") for k in valid}
    for case, item in zip(cases, rows[33:36]):
        times = item["results"]
        if (item["copies"], item["inplace"]) != case or set(times) != valid:
            raise ValueError("different streamed benchmark")
        for key, t in times.items():
            timing(t, rounds=13)
            for clock in ("device", "host"):
                rates[key] = min(rates[key], times["previous"][clock] / t[clock])
    key = last.get("selected")
    if (last["worst"] != rates or key not in kernels or key not in valid
            or rates[key] != max(rates.values()) or rates[key] < 1.04):
        raise ValueError("no measured improvement on the static stream")
    return key


def checked_stream(log, reference, driver, available, small):
    provider = (reference / "libinfinilm_nt_biv150.so").resolve(strict=True)
    current = json.loads(provider.with_name("link.json").read_text())
    if (small != current["small"] or current["library"] != sha(provider)
            or current["tiles"]["delta"] != "128_1"):
        raise ValueError("static projection reference changed")
    rows = read(log)
    manifests = {sha(available[k][0].parent / "manifest.json") for k in rows[0]["kernels"]}
    if len(manifests) != 1:
        raise ValueError("mixed stream kernels")
    return stream_projection(rows, deployed=small["dense_1_1544_2048"], previous=current["library"],
                             probes=manifests.pop(), driver=sha(driver))
