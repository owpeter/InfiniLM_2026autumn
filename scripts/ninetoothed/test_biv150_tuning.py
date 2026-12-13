"""CPU checks for the optional measured BI-V150 table."""
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from biv150_tuning import emit_tuning, read_profiles, sha


class Tuning(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        manifest = self.root / "manifest.json"
        manifest.write_text("{}")
        self.digest = sha(manifest)
        self.available = {}
        names = ["addnorm_1_1", "k512_2032032_2", "ksum_2032000_1", "ksum_4032000_1",
                 "dprep_1_1", "dscan_4_2", "widegate_64_1", "widedown_12808_2"]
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

    def test_default(self):
        header = self.emit(read_profiles([], {}))
        self.assertNotIn("launch_", header)
        self.assertIn("return nullptr", header)

    def test_valid(self):
        add, mm, join, _, prep, scan, gate, down = self.available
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

    def test_bad_layout(self):
        add, mm, join, other, prep, scan, gate, down = self.available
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


if __name__ == "__main__":
    unittest.main()
