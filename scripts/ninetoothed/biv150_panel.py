"""Partial-decode and small-prompt scheduling for the BI-V150 TP8 bridge."""
from statistics import median

from biv150_single import timing


SPANS = {"partial": (2, 3, 5, 8, 12, 15), "short": (17, 24, 31, 32, 33, 48, 64)}
ROUTES = ("scatter", "local", "repeat", "invalid")
GATE = "ix_g4k256w1f"
DOWN = "ix_down4_nk_n128k16w2"


def selection(rows, group):
    """Accept only a complete measured gate/down pair with guarded writes."""
    sizes = SPANS[group]
    trials = [r for r in rows if r.get("paired") and r["n"] in sizes]
    expected = [(n, label) for n in sizes for label in ROUTES]
    if [(r["n"], r["case"]) for r in trials] != expected:
        raise ValueError("incomplete panel timing matrix")
    names = trials[0]["names"]
    if names.get("plan0") != [GATE, DOWN] or len(names) != len(set(map(tuple, names.values()))):
        raise ValueError("wrong partial expert baseline")
    speeds = {k: [] for k in names}
    for r in trials:
        if r["names"] != names or set(r["times"]) != set(names):
            raise ValueError("different panels across route patterns")
        for key, times in r["times"].items():
            timing(times)
            speeds[key].append(r["times"]["plan0"]["device"] / times["device"])
    best = max((k for k in speeds if min(speeds[k]) >= .97), key=lambda k: median(speeds[k]))
    ratio, minimum = median(speeds[best]), min(speeds[best])
    pair = names[best if ratio > 1.04 else "plan0"]
    [summary] = [r for r in rows if r.get("group") == group and "pair" in r]
    if (summary["pair"] != pair or summary["middle"] != ratio or summary["lowest"] != minimum
            or summary["all_ratios"] != speeds):
        raise ValueError("unverified paired timing")
    return pair


def panels(rows, experts):
    if (not experts or rows[0]["previous"] != experts or rows[-1]["previous"] != experts
            or rows[0]["probes"] != rows[-1]["probes"] or rows[-1]["cases"] != 41
            or not rows[-1]["complete"] or sum(bool(r.get("paired")) for r in rows) != 52):
        raise ValueError("different reference or incomplete panel test")
    result = {}
    for group, sizes in SPANS.items():
        gate, down = selection(rows, group)
        # This registration retains the original 128-column workspace and
        # the measured down projection. A fused 64-column pair cannot alias it.
        if gate == GATE or down != DOWN or not gate.startswith("ix5_panelgate_"):
            continue
        if gate not in rows[0]["kernels"]:
            raise ValueError("missing panel kernel")
        for n in sizes:
            for label in ROUTES if n == sizes[0] else ROUTES[:-1]:
                [r] = [r for r in rows if r.get("group") == group and r.get("n") == n and
                       r.get("case") == label and r.get("control") == GATE]
                if gate not in r["times"] or r["errors"][gate][1]:
                    raise ValueError("missing matching one-stage gate result")
        result[group] = gate
    return result
