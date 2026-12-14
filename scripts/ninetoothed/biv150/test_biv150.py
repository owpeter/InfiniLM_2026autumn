"""CPU-only regression checks for the BI-V150 build and evaluation tools."""
import ast
from decimal import Decimal
import hashlib
import re
import unittest

import build_aot
import metrics
import record
import run_pair
import screen


class TestBIProfile(unittest.TestCase):
    def test_selected_symbols_and_peer_pitches(self):
        kernels, targets, core, prompt = build_aot.schedule(False)
        self.assertEqual((len(kernels), len(core), len(prompt)), (95, 66, 20))
        self.assertEqual(set(kernels), set(targets))
        self.assertTrue(record.verify_table()["packed32"])
        self.assertEqual({name for name in targets if targets[name] == "extras"}, set(build_aot.EXTRAS))
        extended, _, _, _ = build_aot.schedule(True)
        self.assertEqual(len(extended), 101)
        self.assertEqual(extended["sum8_512_2"]["strides"][0][0], 32768)
        self.assertEqual(extended["bulk8_512_2"]["strides"][0][0], 1048576)

    def test_pinned_prompt_jobs(self):
        pinned = {op for kinds, *_ in build_aot.PROMPT_PINS for op in kinds}
        kernels, _, _, prompt = build_aot.schedule(False)
        jobs = [name for name, cfg in kernels.items() if cfg["op"] in pinned]
        self.assertEqual(set(jobs), {name for name in prompt if name.startswith("ix5_")})
        self.assertEqual(len(jobs), 6)
        for name in jobs:
            self.assertEqual("src/ninetoothed/ops/" + kernels[name]["source"], build_aot.PROMPT_SOURCE)

    def test_driver_hashes(self):
        for name, expected in run_pair.PINNED.items():
            if name == "config.json":
                continue
            folder = run_pair.CANDIDATE if "/" in name else run_pair.HERE
            data = (folder / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)

    def test_gate_uses_signed_count_both_ways(self):
        a = dict(subjects=57, total=14042, correct=11080)
        for sign in (-1, 1):
            self.assertLess(abs(metrics.gate(a, dict(a, correct=11080 + sign * 140))), 1)
            with self.assertRaises(ValueError):
                metrics.gate(a, dict(a, correct=11080 + sign * 141))
        with self.assertRaises(ValueError):
            metrics.gate(a, dict(a, total=14041))
        with self.assertRaises(ValueError):
            metrics.gate(a, dict(a, subjects=56))

    @staticmethod
    def run_data(ms):
        rows = []
        for b, i, o in sorted(metrics.EXPECTED):
            rows.append(dict(shape=[b, i, o], elapsed_ms=str(o * ms), total_ms=str(o * ms + 10),
                             ttft_ms=str(ms), itl_ms=str(ms), prefill_tps=str(b * i * 1000 // ms),
                             decode_tps=str(b * 1000 // ms)))
        return dict(subjects=57, total=14042, correct=11080, points=rows)

    def test_feasible_points_and_score(self):
        base = self.run_data(100)
        opt = self.run_data(10)
        result = metrics.compare(dict(reference=base, candidate=opt))
        self.assertEqual(result["compatibility_score"], "160.0")
        # Fixed call overhead makes total_time speedup strictly lower than 10.
        self.assertLess(Decimal(result["speedup"]), 10)
        self.assertEqual(result["points_over_10x"], 0)
        self.assertEqual(metrics.stage_score(Decimal("0.50")), -5)
        for bad in (opt["points"][:-1], opt["points"] + opt["points"][:1]):
            with self.assertRaises(ValueError):
                metrics.points(dict(points=bad))
        opt["points"][1]["prefill_tps"] = "1.0"
        with self.assertRaises(ValueError):
            metrics.points(opt)

    def test_stable_letter_matches_pinned_parser(self):
        path = run_pair.CANDIDATE / "test/bench/test_benchmark.py"
        parser = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                      if isinstance(n, ast.FunctionDef) and n.name == "extract_answer_mmlu")
        ns = {"re": re}
        exec(compile(ast.Module(body=[parser], type_ignores=[]), str(path), "exec"), ns)
        for prefix in ["A.", "c ", "0 B,", "3. D\n", "the answer is (a)"]:
            for suffix in ("A", " 3", "BCD", "option C.", ""):
                self.assertEqual(screen.stable_letter(prefix), ns[parser.name](prefix + suffix))
        for prefix in ["A", "0 ", "1", "AB.", "Apple", "_B:", "3. D", "A1 ", "甲A。"]:
            self.assertIsNone(screen.stable_letter(prefix))

    def test_screen_restores_finished_check(self):
        class Engine:
            def _check_request_finished(self, req, token):
                return token == 1

        class Request:
            generated_text = "D. "

        engine, req = Engine(), Request()
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with screen.finish_closed_letters(engine, "screen"):
                self.assertTrue(engine._check_request_finished(req, 0))
                self.assertEqual(req.finish_reason, "screen")
                raise RuntimeError("interrupted")
        self.assertFalse(engine._check_request_finished(req, 0))
        self.assertTrue(engine._check_request_finished(req, 1))

    def test_held_out_ids_ignore_answers(self):
        a = {key: [{"answer": value}] * 20 for key, value in (("a", 0), ("b", 2))}
        b = {key: [{"answer": 1}] * 20 for key in reversed(a)}
        self.assertEqual(screen.select(a, 4), screen.select(b, 4))
        self.assertEqual(len(screen.select(b, 0)), 40)


if __name__ == "__main__":
    unittest.main()
