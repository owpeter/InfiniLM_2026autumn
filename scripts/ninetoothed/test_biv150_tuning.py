"""CPU checks for the optional measured BI-V150 table."""
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from biv150_tuning import emit_tuning, read_profiles, sha
from biv150_single import SHAPES, projections, routed, head_statistics, stream_projection
from biv150_intervals import interval_lengths, select_intervals
from biv150_prompts import projection_samples, verified_prompts


class Tuning(unittest.TestCase):
    def test_head_pair_requires_bitwise_state_and_measured_win(self):
        def record():
            keys = {f"{s}_{w}" for s in (64, 128) for w in (1, 2, 4, 8, 16, 32)} | {"previous"}

            def times(v):
                return dict(device=v, host=v, samples=[[v, v] for _ in range(9)])

            rows = [dict(previous="lib", probes="aot", driver="driver")]
            for n in (1, 16):
                rows.extend(dict(n=n, seed=i, inplace=alias,
                                 checked={k: dict(exact=True, delta=[0] * 7) for k in keys})
                            for i in range(6) for alias in (False, True))
                rows.extend(dict(n=n, copies=c, inplace=alias,
                                 results={k: times(8 if k == "64_1" else 10) for k in keys})
                            for c, alias in ((1, True), (16, False), (16, True)))
                rows.append(dict(n=n, exact=sorted(keys), selected="64_1",
                                 worst={k: 1.25 if k == "64_1" else 1. for k in keys}))
            rows.append(dict(complete=True, paired_cases=24, selected={"1": "64_1", "16": "64_1"}))
            return rows

        expected = dict(headconv="ix5_headconv1_64_1", headstep="ix5_headstep1_1_1")
        rows = record()
        self.assertEqual(head_statistics(rows, **rows[0]), expected)
        for edit in (lambda r: r[1]["checked"]["64_1"].update(exact=False),
                     lambda r: r[7]["checked"]["64_1"].update(delta=[.01] * 7),
                     lambda r: r[13]["results"]["64_1"].update(host=3.),
                     lambda r: r[14].update(inplace=True),
                     lambda r: r[-1].update(paired_cases=23)):
            rows = record()
            edit(rows)
            with self.assertRaises(ValueError):
                head_statistics(rows, **rows[0])

    def test_stream_needs_exact_history_and_three_speedups(self):
        key = "ix5_statev_11024_1"
        identity = dict(deployed="ix5_row1544_11024_1", previous="ref", probes="kernels", driver="bench")

        def fixture():
            def t(v):
                return dict(device=v, host=v, samples=[[v, v] for _ in range(13)])

            def checks():
                return {name: dict(exact_projection=True, exact_bits=True, max_abs=[0.] * 5)
                        for name in (key, "previous")}

            rows = [dict(kernels=[key], **identity)]
            rows.extend(dict(seed=i, inplace=alias, repetitions=12 if alias else 1, checked=checks())
                        for i in range(16) for alias in (False, True))
            rows.extend(dict(copies=n, inplace=alias, results={"previous": t(10), key: t(8)})
                        for n, alias in ((1, True), (16, False), (16, True)))
            rows.append(dict(checked=32, selected=key, worst={"previous": 1., key: 1.25},
                             single_warp=True, complete=True, **identity))
            return rows

        self.assertEqual(stream_projection(fixture(), **identity), key)
        for change in [lambda r: r[2].update(repetitions=1),
                       lambda r: r[1]["checked"][key].update(exact_bits=False),
                       lambda r: r[3]["checked"][key].update(max_abs=[0, 0, 0, .01, 0]),
                       lambda r: r[34]["results"][key].update(device=4.),
                       lambda r: r[-1].update(driver="other"),
                       lambda r: r[-1].update(single_warp=False)]:
            rows = fixture()
            change(rows)
            with self.assertRaises(ValueError):
                stream_projection(rows, **identity)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        manifest = self.root / "manifest.json"
        manifest.write_text("{}")
        self.digest = sha(manifest)
        self.available = {}
        names = ["addnorm_1_1", "k512_2032032_2", "ksum_2032000_1", "ksum_4032000_1",
                 "dprep_1_1", "dscan_4_2", "widegate_64_1", "widedown_12808_2",
                 "drange_16_2", "drun_32_2", "pconv_4128_1", "pfinish_256_4"]
        for name in names:
            key = "ix5_" + name
            d = self.root / key
            d.mkdir()
            (d / "probe.so").write_text("abc")
            (d / (key + ".cpp")).write_text("// test")
            self.available[key] = (d, sha(d / "probe.so"))

    def log(self, *messages):
        file = self.root / f"probe{len(list(self.root.glob('*.log')))}.log"
        file.write_text("\n".join(map(json.dumps, messages)) + "\n")
        return file

    def emit(self, table, split=8):
        h, items = StringIO(), []
        emit_tuning(h, table, self.available, items, {"sact": f"ix5_sact_{split}0000_1"})
        self.assertEqual(len(items), len(set(items)))
        return h.getvalue()

    def interval_rows(self, kind):
        add, _, _, _, prep, scan, *_ = self.available
        key = scan if kind == "stage_range" else add

        def timing(t):
            return dict(samples=[[t, t + 2]] * 5, host=t + 2, device=t)
        return [dict(rows=n, checked=True, prep=prep, measurements={"native": timing(6), key: timing(5)})
                for n in interval_lengths()]

    def test_bounded_intervals(self):
        files = []
        for kind in ("stage_range", "norm_range"):
            rows = self.interval_rows(kind)
            schedule = select_intervals(kind, rows)
            self.assertEqual(set(schedule), {"32_127", "128_511", "512_2048"})
            files.append(self.log(dict(interval=kind, probes=self.digest), *rows, dict(complete=True, schedule=schedule)))
        picked = read_profiles(files, self.available)
        picked["addnorm"] = {"128": "ix5_addnorm_1_1"}
        header = self.emit(picked)
        self.assertIn("if (n == 1 && t >= 32 && t <= 127)", header)
        self.assertIn("if (n >= 512 && n <= 2048)", header)
        self.assertLess(header.index("if (n == 128)"), header.index("if (n >= 128"))

    def test_skip_weak_interval(self):
        rows = self.interval_rows("stage_range")
        rows[1]["measurements"]["native"] = rows[1]["measurements"]["ix5_dscan_4_2"]
        table = select_intervals("stage_range", rows)
        self.assertEqual(set(table), {"128_511", "512_2048"})
        altered = table | {"32_127": ["ix5_dprep_1_1", "ix5_dscan_4_2"]}
        with self.assertRaises(ValueError):
            read_profiles([self.log(dict(interval="stage_range", probes=self.digest), *rows,
                                    dict(complete=True, schedule=altered))], self.available)
        with self.assertRaises(ValueError):
            self.emit({"stage_range": {"16_127": altered["32_127"]}})

    def test_reject_incomplete_interval(self):
        rows = self.interval_rows("norm_range")
        for payload in (rows[:3], rows + rows[:1], [dict(rows[0], checked=False), *rows[1:]]):
            with self.assertRaises(ValueError):
                select_intervals("norm_range", payload)
        for times in ({"samples": [[1, 2]] * 5, "host": 2, "device": .9},
                      {"samples": [[1, 2]] * 3, "host": 2, "device": 1},
                      {"samples": [[1, float("inf")]] * 5, "host": float("inf"), "device": 1}):
            rows[0]["measurements"]["native"] = times
            with self.assertRaises(ValueError):
                select_intervals("norm_range", rows)

    def test_direct_mixed_experts(self):
        names = ["ix5_direct_10512_1", "ix5_ordered_4_1"]
        rows = [dict(rows=n, checked=True, worst=.001) for n in (1, 3, 16, 32)]
        for name, kind, base in zip(names, ("direct", "suffix"), ("ix_g4k256w1f", "ix5_sharedv_32_2")):
            d = self.root / name
            d.mkdir()
            (d / "probe.so").write_text(kind)
            self.available[name] = (d, sha(d / "probe.so"))
            rows.append(dict(kind=kind, baseline=base, fastest=name, ratio=1.25,
                             rotating={name: 8, base: 10}, reused={name: 4, base: 5}))
        rows.append(dict(direct=names, max_abs=.001, baseline="base", complete=True, probes=self.digest))
        ok = self.log(*rows)
        picks = read_profiles([ok], self.available, "base")
        self.assertIn("INFINILM_IX_DIRECT_GEMV", self.emit(picks))
        with self.assertRaises(ValueError):
            read_profiles([ok], self.available, "other")
        rows[-2]["reused"][names[1]] = 7
        with self.assertRaises(ValueError):
            read_profiles([self.log(*rows)], self.available, "base")
        rows[-2]["reused"][names[1]] = 4
        with self.assertRaises(ValueError):
            read_profiles([self.log(*rows[1:])], self.available, "base")
        rows[-1]["max_abs"] = float("nan")
        with self.assertRaises(ValueError):
            read_profiles([self.log(*rows)], self.available, "base")

    def test_optional_packed64(self):
        args = dict(header=StringIO(), schedules={}, available=self.available, sources=[], split={})
        with self.assertRaisesRegex(ValueError, "requires packed32"):
            emit_tuning(**args, packed64=True)
        for name in ("drange32_16_2", "drun_64_4", "pconv32_2128_1", "pfinish_128_1",
                     "rstep_4_1", "shard_2048_1", "resolve_2048_1", "drange64_16_2", "pconv64_2128_1"):
            key = "ix5_" + name
            if "64_" in name and name.startswith(("drange", "pconv")):
                with self.assertRaisesRegex(ValueError, "missing packed.*" + key):
                    emit_tuning(StringIO(), {}, self.available, [], {}, packed32=True, packed64=True)
            folder = self.root / key
            folder.mkdir()
            (folder / "probe.so").write_text("packed")
            (folder / (key + ".cpp")).write_text("// test")
            self.available[key] = (folder, sha(folder / "probe.so"))
        emit_tuning(**args, packed32=True, packed64=True)
        self.assertEqual(len(set(args["sources"])), 9)
        header = args["header"].getvalue()
        self.assertEqual(header.count("n >= 17 && n <= 32"), 4)
        self.assertEqual(header.count("n >= 33 && n <= 64"), 4)
        self.assertEqual(header.count("n <= 64 && t >= 64 * n && t <= 4096)"), 2)
        self.assertIn("#define INFINILM_IX_PACKED64_LINKED 1", header)
        for packed in (False, True):
            with self.assertRaisesRegex(ValueError, "requires packed64"):
                emit_tuning(StringIO(), {}, self.available, [], {}, packed32=packed, long_prefill=True)
        extended = StringIO()
        emit_tuning(extended, {}, self.available, [], {}, packed32=True, packed64=True, long_prefill=True)
        text = extended.getvalue()
        self.assertEqual(text.count("n <= 64 && t >= 64 * n && t <= 8192)"), 2)
        self.assertEqual(text.count("n <= 32 && t >= 64 * n && t <= 256 * n && t <= 8192)"), 2)
        self.assertEqual(text.replace("t <= 8192)", "t <= 4096)"), header)
        (folder / "probe.so").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed library"):
            emit_tuning(StringIO(), {}, self.available, [], {}, packed32=True, packed64=True)

    def test_optional_packed32(self):
        self.assertNotIn("PACKED32_LINKED", self.emit({}))
        with self.assertRaisesRegex(ValueError, "missing packed"):
            emit_tuning(StringIO(), {}, self.available, [], {}, packed32=True)
        for name in ("drange32_16_2", "drun_64_4", "pconv32_2128_1", "pfinish_128_1",
                     "rstep_4_1", "shard_2048_1", "resolve_2048_1"):
            key = "ix5_" + name
            d = self.root / key
            d.mkdir()
            (d / "probe.so").write_text("packed")
            (d / (key + ".cpp")).write_text("// test")
            self.available[key] = (d, sha(d / "probe.so"))
        stream, sources = StringIO(), []
        table = {"step": {"16": "ix5_rstep_4_1"}}
        emit_tuning(stream, table, self.available, sources, {}, packed32=True)
        header = stream.getvalue()
        self.assertEqual(len(set(sources)), 7)
        self.assertEqual(len(sources), 7)
        self.assertEqual(header.count("n >= 17 && n <= 32"), 4)
        self.assertEqual(header.count("t <= 4096)"), 2)
        self.assertIn("if (n == 16)", header)
        self.assertIn("{10, launch_ix5_shard_2048_1, launch_ix5_resolve_2048_1}", header)
        (d / "probe.so").write_text("different")
        with self.assertRaisesRegex(ValueError, "changed library"):
            emit_tuning(StringIO(), table, self.available, [], {}, packed32=True)

    def test_default(self):
        header = self.emit(read_profiles([], {}))
        self.assertNotIn("launch_", header)
        self.assertIn("return nullptr", header)

    def test_valid(self):
        add, mm, join, _, prep, scan, gate, down, *_ = self.available
        dense = "dense_16_2048_512"
        mix = {"random": 1.2, "concentrated": 1.0}
        files = [
            self.log(dict(probes=self.digest), dict(rows=16, best=add, ratio=1.08),
                     dict(rows=31, best=add, ratio=1.06), dict(complete=True, choices={16: add, 31: add})),
            self.log(dict(probes=self.digest), dict(case="1_32", ratio=2., checked=True, fastest=[prep, scan]),
                     dict(complete=True, schedule={"1_32": [prep, scan]})),
            self.log(dict(native="ops", manifest=self.digest), dict(case=dense, parts=2, fastest=join),
                     dict(case=dense, best=mm, ratio=1.12), dict(complete=True, schedule={dense: [mm, join]})),
            self.log(dict(complete=True, manifest=self.digest, gate=dict(best=gate, ratios=mix),
                          down=dict(best=down, ratios=dict(mix, random=.95)))),
        ]
        result = read_profiles(files, self.available)
        header = self.emit(result)
        self.assertEqual(len(header.split("#include")) - 1, 6)
        self.assertNotIn(down, header)
        self.assertIn(gate, header)
        self.assertIn("return {2, launch_", header)
        self.assertIn("t == 32", header)
        with self.assertRaises(ValueError):
            self.emit(result, split=4)
        with self.assertRaises(ValueError):
            read_profiles(files + files[:1], self.available)

    def test_bad_receipts(self):
        add = next(iter(self.available))
        for identity, ratio, ok in ((self.digest, 1.05, True), ("wrong", 1.2, True),
                                    (self.digest, float("nan"), True), (self.digest, 1.2, False)):
            invalid = self.log(dict(probes=identity), dict(rows=1, best=add, ratio=ratio),
                               dict(complete=ok, choices={1: add}))
            with self.assertRaises(ValueError):
                read_profiles([invalid], self.available)

    def test_rank_max(self):
        def fastest(op, width):
            key = f"ix5_{op}_{width}_2"
            folder = self.root / key
            folder.mkdir(exist_ok=True)
            (folder / "probe.so").write_text(op)
            self.available[key] = folder, sha(folder / "probe.so")
            return key

        def choices(n):
            tests = {}
            for w in (256, 512, 1024, 2048, 4096):
                a, b = fastest("shard", w), fastest("resolve", w)
                us = 1 if w == 1024 else 3
                tests[w] = dict(us=us + 2, words=n * 2 * ((18992 + w - 1) // w), first=a, second=b,
                                shard={a: dict(device=us)}, resolve={b: dict(device=2)})
            return dict(rows=n, choices=tests)

        records = [choices(n) for n in (1, 3, 16)]
        receipt = dict(complete=True, schedule={1: 1024, 3: 1024, 16: 1024}, probes=self.digest)
        result = read_profiles([self.log(*records, receipt)], self.available)
        header = self.emit(result)
        self.assertIn("return {19, launch_ix5_shard_1024_2", header)
        self.assertNotIn("ix5_shard_2048", header)
        result["vocab"]["16"][1] = "ix5_resolve_256_2"
        with self.assertRaises(ValueError):
            self.emit(result)
        receipt["schedule"][16] = 512
        with self.assertRaises(ValueError):
            read_profiles([self.log(*records, receipt)], self.available)
        receipt["schedule"][16] = 1024
        records[0]["choices"][1024]["words"] -= 1
        with self.assertRaises(ValueError):
            read_profiles([self.log(*records, receipt)], self.available)

    def test_block_scan_filter(self):
        a, b, c = "ix5_dfactor_16_1", "ix5_dblock_32_1", "ix5_dsplit_16_1"
        for key in (a, b, c):
            folder = self.root / key
            folder.mkdir()
            (folder / "probe.so").write_text(key)
            self.available[key] = folder, sha(folder / "probe.so")
        def timing(n, rounds=7):
            return dict(device=n, samples=[[n, n + 1]] * rounds)
        checks = [dict(edge=tag, checked=True, same=same, pattern="random")
                  for tag, same in [("1_32", True), ("4_96", True), ("3_192", False)]]
        checks += [dict(edge="2_160", checked=True, same=False, pattern=flag)
                   for flag in ("slow", "fast", "keys", "identical", "off")]
        rows, selected = [], {}
        for tag in ("1_32", "1_1024", "16_512", "16_16384"):
            measured = {b: timing(3), c: timing(5), "native": timing(6)}
            current = "native"
            if tag.startswith("1_"):
                measured["staged"] = timing(5.2)
                current = "staged"
            else:
                selected[tag] = [a, c]
            rows.append(dict(case=tag, checked=True, prep={a: timing(1, 5)},
                             fastest=[a, b], current=current, measured=measured))
        info = dict(old=self.digest, new=self.digest)
        result = dict(complete=True, selected=selected, rejected=[[a, b, "keys"]])

        def load():
            return read_profiles([self.log(info, *checks, *rows, dict(failed=[a, b]), result)], self.available)

        pick = load()
        self.assertEqual(pick, {"blocks": selected})
        self.assertIn("if (n == 16 && t == 16384)", self.emit(pick))
        for key in ("16_240", "1_17", "2_64", "1_16385"):
            with self.assertRaises(ValueError):
                self.emit({"blocks": {key: [a, b]}})
        selected["1_32"] = [a, b]
        with self.assertRaises(ValueError):
            load()
        del selected["1_32"]
        rows[-1]["measured"][c]["device"] = 4.9
        with self.assertRaises(ValueError):
            load()
        rows[-1]["measured"][c] = timing(5)
        checks.pop()
        with self.assertRaises(ValueError):
            load()

    def test_measured_picks_and_steps(self):
        base, router, step, joint = "ix5_vector_0_1", "ix5_first_10_1", "ix5_rstep_8_1", "ix5_rjoint_128_4"
        for name in (base, router, step, joint):
            d = self.root / name
            d.mkdir()
            (d / "probe.so").write_text(name)
            (d / (name + ".cpp")).write_text("// test")
            self.available[name] = d, sha(d / "probe.so")

        def times(n, ref, candidate):
            return dict(rows=n, rotating={ref: 6., candidate: 5.}, reused={ref: 4., candidate: 4.},
                        winner=candidate, ratio=1.2)

        route = dict(probes=self.digest, base=base, router=self.available[base][1])
        checked = [[n, "random"] for n in (1, 3, 16, 37, 129)]
        checked += [[16, mode] for mode in ("ties", "extreme", "invalid")]
        checked += [[512, "random"], [1024, "ties"], [16384, "random"]]
        routes = [times(n, base, router) for n in (1, 16, 32, 128, 512, 1024, 16384)]
        picks = {str(row["rows"]): router for row in routes}
        selected = dict(complete=True, rejected=[], max_abs={router: 0.}, picks=picks)

        def pick_log():
            return self.log(route, *(dict(checked=v) for v in checked), *routes, selected)

        start = dict(probes=self.digest, experts="known")
        edges = [[n, alias, "normal"] for n in (1, 3, 7, 16) for alias in (False, True)]
        edges += [[4, True, mode] for mode in ("reset", "no_change", "zeros", "small", "extreme", "invalid")]
        rows = [times(n, "base", step) for n in (1, 16)]
        chosen = dict(complete=True, rejected=[joint], max_abs={step: [.002, .001]},
                      step={"1": step, "16": step})

        def step_log():
            return self.log(start, *(dict(edge=v, checked=True) for v in edges), dict(rejected_tile=joint),
                            *rows, chosen)

        def load():
            return read_profiles([step_log(), pick_log()], self.available, "known")

        table = load()
        self.assertEqual(table, {"picks": picks, "step": chosen["step"]})
        code = self.emit(table)
        self.assertIn("launch_" + step, code)
        self.assertIn("launch_" + router, code)
        self.assertNotIn("launch_" + joint, code)
        self.assertIn("nullptr, launch_" + joint, self.emit({"step": {"1": joint}}))
        for invalid in ({"step": {"3": step}}, {"picks": {"16": step}}, {"step": {"1": router}}):
            with self.assertRaises(ValueError):
                self.emit(invalid)
        for obj, key, val in ((chosen, "rejected", []), (rows[0], "ratio", 2.),
                              (rows[1]["reused"], step, 4.2), (routes[2]["rotating"], base, float("nan")),
                              (selected["max_abs"], router, .01), (route, "router", "other"),
                              (start, "experts", "wrong")):
            old, obj[key] = obj[key], val
            with self.assertRaises(ValueError):
                load()
            obj[key] = old
        checked.pop()
        with self.assertRaises(ValueError):
            load()

    def test_bad_layout(self):
        add, mm, join, other, prep, scan, gate, down, *_ = self.available
        for invalid in ({"sliced": {"dense_16_2048_512": [mm, other]}},
                        {"sliced": {"dense_1_2048_512": [mm, join]}},
                        {"sliced": {"dense_16_1536_2048": [mm, join]}},
                        {"addnorm": {"0": add}}, {"addnorm": {"1": prep}},
                        {"wide": {"down": gate}}, {"staged": {"1_65536": [prep, scan]}},
                        {"staged": {"16_512": [scan, prep]}}):
            with self.assertRaises(ValueError):
                self.emit(invalid)
        (self.available[add][0] / "probe.so").write_text("changed")
        with self.assertRaises(ValueError):
            self.emit({"addnorm": {"1": add}})


    def test_bounded_prompt_tables(self):
        first, second = "ix5_drange_16_2", "ix5_drun_32_2"
        conv, gate = "ix5_pconv_4128_1", "ix5_pfinish_256_4"
        text = self.emit({"ragged": {"many_2_4": [first, second]}, "prompt_delta": {"short": [conv, gate]}})
        self.assertIn("n >= 2 && n <= 4 && t >= 64 * n && t <= 282 * n", text)
        self.assertIn("n >= 1 && n <= 1 && t >= 32 * n && t <= 127 * n", text)
        for invalid in ({"ragged": {"many_2_5": [first, second]}},
                        {"prompt_delta": {"packed": [gate, conv]}},
                        {"ragged": {"one_64_127": [conv, second]}}):
            with self.assertRaises(ValueError):
                self.emit(invalid)

    def test_full_projection_sweep_required(self):
        def entry(t, repeats):
            return dict(device=t, host=t + 1, samples=[[t, t + 1]] * repeats)

        def grid(first, n):
            return {first: entry(1., 5), **{str(i): entry(2., 5) for i in range(n - 1)}}
        pair = ["ix5_pconv_4128_1", "ix5_pfinish_256_4"]
        records = [{"packed_delta": self.digest}]
        shapes = [(1,), (2,), (3,), (4,), (0, 1, 8, 1, 0), (4, 0, 3, 8, 0, 8),
                  (33,), (2, 3, 13, 5), (1,) * 16, tuple(range(1, 17)), (127,)]
        records.extend(dict(edges=x, checked=True, both=True) for x in shapes)
        accepted = {}
        for tag, lengths in projection_samples():
            if tag not in accepted:
                records.append(dict(chosen=tag, conv=grid(pair[0], 18), finish=grid(pair[1], 8), pair=pair))
            accepted[tag] = pair
            records.append(dict(case=tag, lengths=lengths, checked=True, pair=pair,
                                measured=dict(native=entry(2., 7), packed=entry(1., 7))))
        records.append(dict(complete=True, prompt_delta=accepted))
        self.assertEqual(verified_prompts(records, "prompt_delta"), accepted)
        self.assertEqual(read_profiles([self.log(*records)], self.available), {"prompt_delta": accepted})
        with self.assertRaises(ValueError):
            verified_prompts(records[:-2] + records[-1:], "prompt_delta")
        records[-2]["measured"]["packed"] = entry(2., 7)
        with self.assertRaises(ValueError):
            verified_prompts(records, "prompt_delta")
        records[-1]["prompt_delta"] = {k: pair for k in accepted if k != "wide"}
        self.assertEqual(verified_prompts(records, "prompt_delta"), records[-1]["prompt_delta"])
        records[-2]["measured"]["native"]["host"] = .5
        with self.assertRaises(ValueError):
            verified_prompts(records, "prompt_delta")


    def test_projected_rows_need_equal_bits_and_all_measurements(self):
        old, winners, rows = {}, {}, []
        for d, k in SHAPES:
            tag = f"dense_1_{d}_{k}"
            key = f"ix5_row{d}_11024_1"
            old[tag], winners[tag] = "native", key
            rows.append(dict(case=tag, verified=8, deployed="native",
                             different={key: 0, "native": 0}, eligible=[key]))
            for i, age in enumerate(("resident", "rotating", "rotating", "resident")):
                values = {n: dict(device=t, host=t, samples=[[t, t]] * 9)
                          for n, t in (("native", 12.), (key, 8.))}
                rows.append(dict(case=tag, repetition=i, weights=age,
                                 count=min(32, max(2, 33554432 // (k * d))), times=values))
            rows.append(dict(case=tag, best=key, gains={key: 1.5}))
        rows.append(dict(selected=winners))
        self.assertEqual(projections(rows, old), winners)
        rows[1]["times"]["native"]["device"] = 24.
        with self.assertRaises(ValueError):
            projections(rows, old)
        rows[1]["times"]["native"]["device"] = 12.
        rows[0]["different"][rows[0]["eligible"][0]] = 1
        with self.assertRaises(ValueError):
            projections(rows, old)

    def test_verified_experts_need_rotating_and_reused_speed(self):
        old = dict(direct="ix5_direct_10512_1", suffix="ix5_ordered_4_1")
        new = dict(direct="ix5_singlegate_10256_1", suffix="ix5_singlemix_4_1")
        base, fast = ("|".join(t.values()) for t in (old, new))
        rows = [dict(base=list(old.values()))]
        rows += [dict(rows=1, checked=True, errors={k: .001 for k in (base + "|" + fast).split("|")})
                 for _ in range(8)]
        for stage in ("mixes", "final"):
            rows.append(dict(stage=stage, rotating={base: 4., fast: 3.}, reused={base: 3., fast: 3.}))
        rows.append(dict(max_abs=.001, rejected=[], winner=fast, activated=list(new.values()), ratio=4./3.))
        self.assertEqual(routed(rows, old), new)
        rows[-2]["reused"][fast] = 4.
        with self.assertRaises(ValueError):
            routed(rows, old)
        rows[-2]["reused"][fast] = 3.
        rows[1]["errors"][new["suffix"]] = float("nan")
        with self.assertRaises(ValueError):
            routed(rows, old)
        with self.assertRaises(ValueError):
            routed(rows[:1] + rows[2:], old)


    def test_panel_gains_must_hold_on_disjoint_and_invalid_experts(self):
        from biv150_panel import DOWN, GATE, ROUTES, SPANS, selection

        rows = []
        names = dict(plan0=[GATE, DOWN], plan1=["ix5_panelgate_10512_1", DOWN])
        for n in SPANS["partial"]:
            for case in ROUTES:
                data = {k: dict(samples=[[x, x]] * 9, device=x, host=x)
                        for k, x in (("plan0", 10.), ("plan1", 8.))}
                rows.append(dict(n=n, case=case, names=names, times=data, paired=True))
        rows.append(dict(group="partial", pair=names["plan1"], middle=1.25, lowest=1.25,
                         all_ratios=dict(plan0=[1.] * 24, plan1=[1.25] * 24)))
        self.assertEqual(selection(rows, "partial"), names["plan1"])
        with self.assertRaises(ValueError):
            selection(rows[1:], "partial")
        rows[-2]["times"]["plan1"] = dict(samples=[[12., 12.]] * 9, device=12., host=12.)
        with self.assertRaises(ValueError):
            selection(rows, "partial")


if __name__ == "__main__":
    unittest.main()
