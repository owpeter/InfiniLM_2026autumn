"""Bind only complete and verified BI-V150 schedules into the private bridge."""
import hashlib
import json
import math
import re

from biv150_intervals import intervals, select_intervals
from biv150_prompts import RAGGED, PROJECTION, verified_prompts


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direct_tiles(records, experts):
    """Verify both halves of the direct GEMV against fresh and reused routes."""
    summary = records[-1]
    if not experts or summary["baseline"] != experts:
        raise ValueError("different baseline expert library")
    cases = [r for r in records if "rows" in r]
    if (sorted(r["rows"] for r in cases) != [1, 3, 16, 32]
            or not all(r["checked"] and 0 <= r["worst"] < 0.1 for r in cases)
            or not 0 <= summary["max_abs"] < 0.1):
        raise ValueError("incomplete direct expert numerical tests")
    result = {}
    for kind, base in (("direct", "ix_g4k256w1f"), ("suffix", "ix5_sharedv_32_2")):
        [record] = [r for r in records if r.get("kind") == kind]
        cold, hot = record["rotating"], record["reused"]
        if (cold.keys() != hot.keys() or record["baseline"] != base
                or not all(math.isfinite(t) and t > 0 for mode in (cold, hot) for t in mode.values())):
            raise ValueError("invalid direct timing")
        safe = [k for k in cold if cold[k] <= cold[base] * 1.02 and hot[k] <= hot[base] * 1.02]
        best = min(safe, key=cold.get)
        ratio = cold[base] / cold[best]
        if record["fastest"] != best or record["ratio"] != ratio:
            raise ValueError("unverified direct selection")
        result[kind] = best if ratio > 1.03 else base
    if summary["direct"] != list(result.values()):
        raise ValueError("inconsistent final direct projection")
    if result["direct"] == "ix_g4k256w1f" or result["suffix"] == "ix5_sharedv_32_2":
        return {}
    return result


def block_tiles(records):
    """Validate joint timing, including factors. Any failed pair stays excluded."""
    rows = [r for r in records if "measured" in r]
    edges = {(r["edge"], r["same"], r["pattern"]) for r in records if r.get("edge") and r["checked"]}
    required = {("1_32", True, "random"), ("4_96", True, "random"), ("3_192", False, "random")}
    required.update(("2_160", False, case) for case in ("slow", "fast", "keys", "identical", "off"))
    if (edges != required or sorted(r["case"] for r in rows) != ["16_16384", "16_512", "1_1024", "1_32"]):
        raise ValueError("missing block scan shape or numeric edge case")
    failed = {tuple(r["failed"]) for r in records if "failed" in r}
    if failed != {(a, b) for a, b, _ in records[-1]["rejected"]}:
        raise ValueError("incomplete blocked scan rejection log")

    def durations(timings, rounds):
        for entry in timings.values():
            samples = entry["samples"]
            if (len(samples) != rounds or any(not (0 < a < math.inf and 0 < b < math.inf) for a, b in samples)
                    or sorted(a for a, _ in samples)[rounds // 2] != entry["device"]):
                raise ValueError("invalid blocked scan timing")
        return {name: entry["device"] for name, entry in timings.items()}

    table = {}
    for row in rows:
        prep, measured = durations(row["prep"], 5), durations(row["measured"], 7)
        setup = min(prep, key=prep.get)
        label = row["case"]
        previous = ["native", "staged"] if label.startswith("1_") else ["native"]
        reference = min(previous, key=measured.get)
        if not row["checked"] or reference != row["current"] or setup != row["fastest"][0]:
            raise ValueError("wrong baseline or factor for block timing")
        valid = [name for name in measured if (setup, name) not in failed]
        winner = min(valid, key=measured.get)
        if measured[reference] > 1.05 * measured[winner]:
            table[label] = [setup, winner]
    if table != records[-1]["selected"]:
        raise ValueError("unverified blocked scan selection")
    return table


def dispatch_tiles(records, group, available, experts):
    """Require the full edge matrix and both address patterns for every enabled shape."""
    first, report = records[0], records[-1]
    if group == "step":
        base = "base"
        shapes = [1, 16]
        checked = [[n, alias, "normal"] for n in (1, 3, 7, 16) for alias in (False, True)]
        checked += [[4, True, mode] for mode in ("reset", "no_change", "zeros", "small", "extreme", "invalid")]
        edges = [r.get("edge") for r in records if r.get("checked") is True]
        if not experts or first["experts"] != experts:
            raise ValueError("gated norm baseline mismatch")
        families = ("ix5_rstep_", "ix5_rjoint_")
    else:
        base = "ix5_vector_0_1"
        shapes = [1, 16, 32, 128, 512, 1024, 16384]
        checked = [[n, "random"] for n in (1, 3, 16, 37, 129)]
        checked += [[16, mode] for mode in ("ties", "extreme", "invalid")]
        checked += [[512, "random"], [1024, "ties"], [16384, "random"]]
        edges = [r["checked"] for r in records if "checked" in r]
        if first["base"] != base or first["router"] != available[base][1]:
            raise ValueError("reference router mismatch")
        families = ("ix5_first_", "ix5_expanded_")
    rows = [r for r in records if "rows" in r]
    if edges != checked or [r["rows"] for r in rows] != shapes:
        raise ValueError("incomplete dispatch checks")
    rejected = set(report["rejected"])
    if rejected != {r["rejected_tile"] for r in records if "rejected_tile" in r}:
        raise ValueError("missing rejection")
    candidates = {name for name, (folder, _) in available.items()
                  if name.startswith(families) and sha(folder.parent / "manifest.json") == first["probes"]}
    if not candidates or not rejected.issubset(candidates):
        raise ValueError("wrong probe set")
    for key in candidates - rejected:
        error = report["max_abs"][key]
        if group == "step":
            if len(error) != 2 or not all(math.isfinite(e) and e >= 0 for e in error):
                raise ValueError("invalid step accuracy")
        elif not 0 <= error <= 4.2e-6:
            raise ValueError("invalid router accuracy")
    result = {}
    for row in rows:
        cold, hot = row["rotating"], row["reused"]
        if (cold.keys() != hot.keys() or set(cold) != (candidates - rejected) | {base}
                or not all(math.isfinite(t) and t > 0 for times in (cold, hot) for t in times.values())):
            raise ValueError("invalid address rotation measurements")
        safe = [k for k in cold if all(times[k] <= times[base] * 1.02 for times in (cold, hot))]
        winner = min(safe, key=cold.get)
        ratio = cold[base] / cold[winner]
        if row["winner"] != winner or not math.isclose(row["ratio"], ratio, rel_tol=1e-9):
            raise ValueError("unverified kernel selection")
        if ratio > 1.05:
            result[str(row["rows"])] = winner
    if report[group] != result:
        raise ValueError("dispatch mismatch")
    return result


def read_profiles(paths, available, experts=None):
    schedules = {}
    for path in paths:
        records = [json.loads(s) for s in path.read_text().splitlines() if s.startswith("{")]
        if not records or not records[-1].get("complete"):
            raise ValueError(f"missing validation summary in {path}")
        report = records[-1]
        if "kernels" in records[0] and "cases" in report and any("all_ratios" in r for r in records):
            from biv150_panel import panels
            group, choices = "panel", panels(records, experts)
            identity = records[0]["probes"]
        elif "step" in report or "picks" in report:
            group = "step" if "step" in report else "picks"
            choices = dispatch_tiles(records, group, available, experts)
            identity = records[0]["probes"]
        elif "prompt_delta" in report:
            group, choices = "prompt_delta", verified_prompts(records, "prompt_delta")
            identity = records[0]["packed_delta"]
        elif "new" in records[0] and "rejected" in report:
            if "ragged" in report:
                group, choices = "ragged", verified_prompts(records, "ragged")
            else:
                group, choices = "blocks", block_tiles(records)
            identity = records[0]["new"]
            if sha(available["ix5_dprep_1_1"][0].parent / "manifest.json") != records[0]["old"]:
                raise ValueError("staged comparison built with different kernels")
        elif "direct" in report:
            group, choices = "gemv", direct_tiles(records, experts)
            identity = report["probes"]
        elif "interval" in records[0]:
            group = records[0]["interval"]
            identity = records[0]["probes"]
            choices = select_intervals(group, records[1:-1])
            if report["schedule"] != choices:
                raise ValueError("unverified length interval")
        elif "choices" in records[0] and "probes" in report:
            group, choices = "vocab", {}
            identity = report["probes"]
            if set(report["schedule"]) != {"1", "3", "16"}:
                raise ValueError("incomplete rank-local argmax tests")
            for tag, width in report["schedule"].items():
                [row] = [rec for rec in records if rec.get("rows") == int(tag)]
                options = row["choices"]
                if set(options) != {"256", "512", "1024", "2048", "4096"}:
                    raise ValueError("missing vocabulary widths")
                for key, pick in options.items():
                    if pick["words"] != 2 * int(tag) * ((18992 + int(key) - 1) // int(key)):
                        raise ValueError("wrong vocabulary gather count")
                    duration = 0
                    for kind, field in (("shard", "first"), ("resolve", "second")):
                        timings = pick[kind]
                        fastest = min(timings, key=lambda k: timings[k]["device"])
                        if not fastest.startswith(f"ix5_{kind}_{key}_") or pick[field] != fastest:
                            raise ValueError("unverified rank-local selection")
                        duration += timings[fastest]["device"]
                    if not 0 < duration < 10000 or duration != pick["us"]:
                        raise ValueError("invalid rank-local timing")
                if str(width) != min(options, key=lambda k: options[k]["us"]):
                    raise ValueError("unverified vocabulary width")
                candidate = options[str(width)]
                choices[tag] = [candidate["first"], candidate["second"]]
        elif "choices" in report:
            group, choices = "addnorm", report["choices"]
            identity = records[0]["probes"]
            for tag, name in choices.items():
                [row] = [rec for rec in records if rec.get("rows") == int(tag)]
                if name != row["best"] or not row["ratio"] > 1.05:
                    raise ValueError(f"unverified norm {tag}")
        elif "gate" in report and "down" in report:
            group, choices = "wide", {}
            identity = report["manifest"]
            for op in ("gate", "down"):
                entry = report[op]
                name = entry["best"]
                ratios = entry["ratios"]
                if not {"random", "concentrated"}.issubset(ratios):
                    raise ValueError("missing mixed and matched route measurements")
                if (name.startswith("ix5_wide" + op + "_") and min(ratios.values()) >= .97
                        and len(ratios) / sum(1 / r for r in ratios.values()) > 1.03):
                    choices[op] = name
        elif "native" in records[0]:
            group, choices = "sliced", report["schedule"]
            identity = records[0]["manifest"]
            for tag, (mm, add) in choices.items():
                [row] = [rec for rec in records if rec.get("case") == tag and "ratio" in rec]
                [join] = [rec for rec in records if rec.get("case") == tag
                          and rec.get("parts") == int(mm.split("_")[2]) // 1000000]
                if not row["ratio"] > 1.06 or mm != row["best"] or add != join["fastest"]:
                    raise ValueError(f"unverified split {tag}")
        else:
            group, choices = "staged", report["schedule"]
            identity = records[0]["probes"]
            for tag, names in choices.items():
                [row] = [rec for rec in records if rec.get("case") == tag and "ratio" in rec]
                if not row["checked"] or not row["ratio"] > 1.05 or names != row["fastest"]:
                    raise ValueError(f"unverified recurrence {tag}")
        if group in schedules:
            raise ValueError(f"duplicate {group}")
        for value in choices.values():
            for name in value if isinstance(value, list) else [value]:
                if sha(available[name][0].parent / "manifest.json") != identity:
                    raise ValueError(f"profile describes a different binary set for {name}")
        schedules[group] = choices
    return schedules


def emit_tuning(header, schedules, available, sources, split, *, packed32=False, packed64=False, long_prefill=False):
    def emit(line):
        print(line, file=header)

    bound = set()

    def bind(name, family):
        fields = re.fullmatch(r"ix5_([a-z0-9]+)_([0-9]+)_([1248])", name)
        if not fields or fields[1] != family:
            raise ValueError(f"wrong kernel family {name} for {family}")
        if name not in bound:
            folder, expected = available[name]
            if sha(folder / "probe.so") != expected:
                raise ValueError(f"changed library {name}")
            emit(f'#include "{folder / (name + ".h")}"')
            sources.extend(sorted(p for p in folder.glob("*.cpp") if not p.name.endswith(".tmp.cpp")))
            bound.add(name)
        return int(fields[2])

    if set(schedules) - {"wide", "panel", "sliced", "staged", "addnorm", "vocab", "norm_range", "stage_range", "gemv",
                            "blocks", "step", "picks", "ragged", "prompt_delta"}:
        raise ValueError("unknown tuning group")
    for op, name in sorted(schedules.get("wide", {}).items()):
        if op not in ("gate", "down"):
            raise ValueError(op)
        tile = bind(name, "wide" + op)
        if op == "gate" and split.get("sact") != "ix5_sact_80000_1":
            raise ValueError("wide gate requires 8 FP32 partials")
        if op == "down":
            width = tile // 100
            if width not in (32, 64, 128):
                raise ValueError("invalid down tile")
            emit(f"constexpr int ix5_widedown_width = {width};")
        emit(f"constexpr auto ix5_wide{op} = launch_{name};")
        emit(f"#define INFINILM_IX_WIDE_{op.upper()} 1")

    for group, name in sorted(schedules.get("panel", {}).items()):
        if group not in ("partial", "short"):
            raise ValueError("unknown batch range")
        bind(name, "panelgate")
        emit(f"constexpr auto ix5_{group}_gate = launch_{name};")
        emit(f"#define INFINILM_IX_PANEL_{group.upper()} 1")

    gemv = schedules.get("gemv")
    if gemv:
        direct, suffix = gemv["direct"], gemv["suffix"]
        family = suffix.split("_")[1]
        if family in ("ordered", "together"):
            bind(direct, "direct")
        elif family in ("singlemix", "branchless", "branchloop"):
            bind(direct, "singlegate")
        else:
            raise ValueError(f"invalid direct projection {suffix}")
        bind(suffix, family)
        emit(f"constexpr auto ix5_one_gate = launch_{direct};")
        emit(f"constexpr auto ix5_one_mix = launch_{suffix};")
        emit("#define INFINILM_IX_DIRECT_GEMV 1")

    # Exact shape entries take priority over the verified intervals below.
    # Unsupported shapes fall back before scratch allocation or launch.
    norm, dense, stage = [], [], []
    for tag, name in sorted(schedules.get("addnorm", {}).items(), key=lambda p: int(p[0])):
        n = int(tag)
        if n <= 0 or n > 16384 or bind(name, "addnorm") not in (1, 2, 4):
            raise ValueError(tag)
        norm.append((n, name))
    for tag, (mm, reduce) in sorted(schedules.get("sliced", {}).items()):
        op, batch, d, k = tag.split("_")
        d, k = int(d), int(k)
        if ((op, batch) != ("dense", "16") or
                (d, k) not in ((1544, 2048), (1536, 2048), (672, 2048), (2048, 512))):
            raise ValueError(tag)
        parts = bind(mm, f"k{k}") // 1000000
        if parts not in (2, 4, 8, 16) or bind(reduce, "ksum") // 1000000 != parts:
            raise ValueError("mismatched FP32 partials")
        dense.append((d, k, parts, mm, reduce))
    for tag, (prep, scan) in sorted(schedules.get("staged", {}).items()):
        batch, tokens = map(int, tag.split("_"))
        if not 1 <= batch <= 16 or not batch < tokens <= 16384:
            raise ValueError(tag)
        bind(prep, "dprep")
        bind(scan, "dscan")
        stage.append((batch, tokens, prep, scan))

    norm_ranges, stage_ranges = [], []
    for tag, name in sorted(schedules.get("norm_range", {}).items()):
        if tag not in intervals() or bind(name, "addnorm") not in (1, 2, 4):
            raise ValueError(tag)
        norm_ranges.append((*map(int, tag.split("_")), name))
    for tag, (prep, scan) in sorted(schedules.get("stage_range", {}).items()):
        if tag not in intervals() or prep != "ix5_dprep_1_1":
            raise ValueError(tag)
        bind(prep, "dprep")
        bind(scan, "dscan")
        stage_ranges.append((*map(int, tag.split("_")), prep, scan))

    def prompt_table(key, bounds, families):
        table = []
        for tag, (first, second) in sorted(schedules.get(key, {}).items()):
            if tag not in bounds:
                raise ValueError(f"unknown {key} interval {tag}")
            a, b = bind(first, families[0]), bind(second, families[1])
            if key == "ragged":
                if a != 16 or b not in (16, 32, 64):
                    raise ValueError(f"invalid ragged scan {tag}")
            elif a // 1000 not in (2, 4, 8, 16) or a % 1000 not in (64, 128, 256) or b not in (64, 128, 256, 512):
                raise ValueError(f"invalid packed projection {tag}")
            table.append((*bounds[tag], first, second))
        return table

    ragged = prompt_table("ragged", RAGGED, ("drange", "drun"))
    projection = prompt_table("prompt_delta", PROJECTION, ("pconv", "pfinish"))
    blocks = []
    for tag, (factor, scan) in sorted(schedules.get("blocks", {}).items()):
        batch, tokens = map(int, tag.split("_"))
        family = scan.split("_")[1]
        if (batch not in (1, 16) or tokens < 16 * batch or tokens > 16384 or tokens % (16 * batch)
                or family not in ("dblock", "dsplit") or bind(factor, "dfactor") != 16
                or bind(scan, family) not in (16, 32, 64)):
            raise ValueError(f"invalid blocked scan {tag}")
        blocks.append((batch, tokens, factor, scan))

    steps, picks = [], []
    for tag, name in sorted(schedules.get("step", {}).items()):
        n = int(tag)
        if n not in (1, 16):
            raise ValueError(tag)
        if name.startswith("ix5_rjoint_") and bind(name, "rjoint") == 128:
            steps.append((n, "nullptr", f"launch_{name}"))
        elif name.startswith("ix5_rstep_") and bind(name, "rstep") in (1, 2, 4, 8, 16, 32, 64):
            steps.append((n, f"launch_{name}", "nullptr"))
        else:
            raise ValueError("unrecognized step kernel")
    for tag, name in sorted(schedules.get("picks", {}).items()):
        n = int(tag)
        if n not in (1, 16, 32, 128, 512, 1024, 16384) or not (
                (name.startswith("ix5_first_") and bind(name, "first") in (0, 10))
                or (name.startswith("ix5_expanded_") and bind(name, "expanded") == 10)):
            raise ValueError("unrecognized router kernel")
        picks.append((n, name))

    vocab = []
    for tag, (start, finish) in sorted(schedules.get("vocab", {}).items()):
        width = bind(start, "shard")
        if int(tag) not in (1, 3, 16) or width not in (256, 512, 1024, 2048, 4096):
            raise ValueError("invalid distributed vocabulary shape")
        if bind(finish, "resolve") != width:
            raise ValueError("incompatible rank-local reductions")
        vocab.append((int(tag), (18992 + width - 1) // width, start, finish))

    if long_prefill and not packed64:
        raise ValueError("long prefill requires packed64")
    max_packed_tokens = 8192 if long_prefill else 4096
    if packed64 and not packed32:
        raise ValueError("packed64 requires packed32")
    if packed32:
        # A second boundary lookup tile is necessary for both the convolution
        # and the scan. The other kernels have a dynamic request dimension.
        for name in ("ix5_drange32_16_2", "ix5_drun_64_4", "ix5_pconv32_2128_1",
                     "ix5_pfinish_128_1", "ix5_rstep_4_1", "ix5_shard_2048_1",
                     "ix5_resolve_2048_1"):
            if name not in available:
                raise ValueError(f"missing packed request kernel {name}")
            bind(name, name.split("_")[1])
        emit("#define INFINILM_IX_PACKED32_LINKED 1")
    if packed64:
        for name in ("ix5_drange64_16_2", "ix5_pconv64_2128_1"):
            if name not in available:
                raise ValueError(f"missing packed request kernel {name}")
            bind(name, name.split("_")[1])
        emit("#define INFINILM_IX_PACKED64_LINKED 1")

    emit("#define INFINILM_IX_TUNED_LINKED 1")
    for f, n in (("Norm", 5), ("Parts", 3), ("Combine", 2), ("Prepare", 6), ("Scan", 11),
                 ("Factor", 7), ("Chunk", 12), ("Step", 7), ("Joint", 10), ("Pick", 5),
                 ("Range", 8), ("Convolve", 6), ("Commit", 10)):
        emit(f"using {f}Fn = NineToothedResult (*)(NineToothedStream" + ", NineToothedTensor" * n + ");")
    emit("struct Sliced { unsigned parts; PartsFn mm; CombineFn sum; };")
    emit("struct Staged { PrepareFn prep; ScanFn scan; };")
    emit("inline NormFn norm_fn(unsigned long long n) {")
    for n, name in norm:
        emit(f"    if (n == {n}) return launch_{name};")
    for lo, hi, name in norm_ranges:
        emit(f"    if (n >= {lo} && n <= {hi}) return launch_{name};")
    emit("    return nullptr;\n}")
    emit("inline Sliced sliced_fn(unsigned long long d, unsigned long long k) {")
    for d, k, parts, mm, reduce in dense:
        emit(f"    if (d == {d} && k == {k}) return {{{parts}, launch_{mm}, launch_{reduce}}};")
    emit("    return {};\n}")
    emit("inline Staged staged_fn(unsigned long long n, unsigned long long t) {")
    for n, t, prep, scan in stage:
        emit(f"    if (n == {n} && t == {t}) return {{launch_{prep}, launch_{scan}}};")
    for lo, hi, prep, scan in stage_ranges:
        emit(f"    if (n == 1 && t >= {lo} && t <= {hi}) return {{launch_{prep}, launch_{scan}}};")
    emit("    return {};\n}")
    emit("struct BlockScan { FactorFn prep; ChunkFn scan; };")
    emit("inline BlockScan block_fn(unsigned long long n, unsigned long long t) {")
    for n, t, factor, scan in blocks:
        emit(f"    if (n == {n} && t == {t}) return {{launch_{factor}, launch_{scan}}};")
    emit("    return {};\n}")
    emit("struct RaggedScan { RangeFn prep; ChunkFn scan; };")
    emit("struct Projection { ConvolveFn conv; CommitFn finish; };")
    for name, function, table in (("RaggedScan", "ragged_fn", ragged), ("Projection", "projection_fn", projection)):
        emit(f"inline {name} {function}(unsigned long long n, unsigned long long t) {{")
        if packed32:
            pair = ("launch_ix5_drange32_16_2, launch_ix5_drun_64_4" if function == "ragged_fn"
                    else "launch_ix5_pconv32_2128_1, launch_ix5_pfinish_128_1")
            emit(f"    if (n >= 17 && n <= 32 && t >= 64 * n && t <= 256 * n && t <= {max_packed_tokens})"
                 f" return {{{pair}}};")
        if packed64:
            pair = ("launch_ix5_drange64_16_2, launch_ix5_drun_64_4" if function == "ragged_fn"
                    else "launch_ix5_pconv64_2128_1, launch_ix5_pfinish_128_1")
            emit(f"    if (n >= 33 && n <= 64 && t >= 64 * n && t <= {max_packed_tokens})"
                 f" return {{{pair}}};")
        for lo, hi, a, b, first, second in table:
            emit(f"    if (n >= {lo} && n <= {hi} && t >= {a} * n && t <= {b} * n)"
                 f" return {{launch_{first}, launch_{second}}};")
        emit("    return {};\n}")
    emit("struct DecodeStep { StepFn step; JointFn joint; };")
    emit("inline DecodeStep step_fn(unsigned long long n) {")
    if packed32:
        emit("    if (n >= 17 && n <= 32) return {launch_ix5_rstep_4_1, nullptr};")
    if packed64:
        emit("    if (n >= 33 && n <= 64) return {launch_ix5_rstep_4_1, nullptr};")
    for n, step, joint in steps:
        emit(f"    if (n == {n}) return {{{step}, {joint}}};")
    emit("    return {};\n}")
    emit("inline PickFn pick_fn(unsigned long long n) {")
    for n, name in picks:
        emit(f"    if (n == {n}) return launch_{name};")
    emit("    return nullptr;\n}")
    emit("struct Vocab { unsigned parts; CombineFn shard; CombineFn resolve; };")
    emit("inline Vocab vocab_fn(unsigned long long n) {")
    if packed32:
        emit("    if (n >= 17 && n <= 32) return {10, launch_ix5_shard_2048_1, launch_ix5_resolve_2048_1};")
    if packed64:
        emit("    if (n >= 33 && n <= 64) return {10, launch_ix5_shard_2048_1, launch_ix5_resolve_2048_1};")
    for n, parts, start, finish in vocab:
        emit(f"    if (n == {n}) return {{{parts}, launch_{start}, launch_{finish}}};")
    emit("    return {};\n}")
