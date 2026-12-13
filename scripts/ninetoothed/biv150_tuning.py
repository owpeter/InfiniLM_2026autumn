"""Bind only complete and verified BI-V150 schedules into the private bridge."""
import hashlib
import json
import re


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_profiles(paths, available):
    schedules = {}
    for path in paths:
        records = [json.loads(s) for s in path.read_text().splitlines() if s.startswith("{")]
        if not records or not records[-1].get("complete"):
            raise ValueError(f"missing validation summary in {path}")
        report = records[-1]
        if "choices" in report:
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


def emit_tuning(header, schedules, available, sources, split):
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

    if set(schedules) - {"wide", "sliced", "staged", "addnorm"}:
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

    # Each entry is built from the exact measured layouts. Unknown shapes
    # must return an empty descriptor before scratch allocation or launch.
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

    emit("#define INFINILM_IX_TUNED_LINKED 1")
    for f, n in (("Norm", 5), ("Parts", 3), ("Combine", 2), ("Prepare", 6), ("Scan", 11)):
        emit(f"using {f}Fn = NineToothedResult (*)(NineToothedStream" + ", NineToothedTensor" * n + ");")
    emit("struct Sliced { unsigned parts; PartsFn mm; CombineFn sum; };")
    emit("struct Staged { PrepareFn prep; ScanFn scan; };")
    emit("inline NormFn norm_fn(unsigned long long n) {")
    for n, name in norm:
        emit(f"    if (n == {n}) return launch_{name};")
    emit("    return nullptr;\n}")
    emit("inline Sliced sliced_fn(unsigned long long d, unsigned long long k) {")
    for d, k, parts, mm, reduce in dense:
        emit(f"    if (d == {d} && k == {k}) return {{{parts}, launch_{mm}, launch_{reduce}}};")
    emit("    return {};\n}")
    emit("inline Staged staged_fn(unsigned long long n, unsigned long long t) {")
    for n, t, prep, scan in stage:
        emit(f"    if (n == {n} && t == {t}) return {{launch_{prep}, launch_{scan}}};")
    emit("    return {};\n}")
