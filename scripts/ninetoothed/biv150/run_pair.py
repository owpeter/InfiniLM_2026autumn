"""Run one diagnostic screen or a full compatibility-controlled MMLU/bench pair."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import metrics

HERE = Path(__file__).resolve().parent
CANDIDATE = HERE.parents[2]
PINNED = {
    'examples/bench.py': '53efdf21cfbfe196dfbd5524eedeb137746b89e262b615ccd18e01ecc8209ae3',
    'test/bench/test_benchmark.py': '955f4145cdaa1fa5c42504db5aa553cf85f18c9c0f1f47c73cf488c06ff54d43',
    'baseline-bench-entry.py': '6d71a8d63d9e99f4bf4d60fb68309af55f7c4d55efc5d007c492aa6666cfd6d0',
    'mmlu_entry.py': '41af95f9cee01ebb4d0b3023f1dc051609f37768303bd292d5fd737eb76d32a4',
    'config.json': '2d483c7cabad7c8704478ed4038fa7e7b2eff840bc00a118eccbe38e2b488303',
}
EFFECTIVE = dict(tensor_parallel_size=8, pipeline_parallel_size=1,
                 moe_ep_size=1, moe_ep_backend='disabled', cache_type='paged',
                 block_size=256, enable_graph=False, enable_prefix_caching=False,
                 attn_backend='flash-attn')
TEST_SPLIT = "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"
FLAGS = ["--device", "iluvatar", "--tp", "8", "--pp", "1", "--ep", "1", "--moe-ep-backend", "disabled",
         "--enable-paged-attn", "--attn", "flash-attn", "--block-size", "256", "--disable-prefix-caching",
         "--top-k", "1", "--top-p", "1.0", "--temperature", "1.0", "--warmup"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root, lib, args, candidate):
    for name, sha in PINNED.items():
        directory = args.model if name == "config.json" else (root if "/" in name else HERE)
        if digest(directory / name) != sha:
            raise ValueError(f"file does not match measured revision: {name}")
    cache = read(args.cache / "manifest.json")
    if (cache["sha256"] != TEST_SPLIT or cache["split"] != "test" or cache["total"] != 14042
            or len(cache["subjects"]) != 57 or sum(cache["subjects"].values()) != 14042):
        raise ValueError("expected the complete pinned MMLU test cache")
    extension, = (root / "python").glob("_infinilm*.so")
    files = [extension, lib / "libinfiniops.so"]
    if candidate:
        files.extend(lib / f"libinfinilm_nt_{x}.so" for x in ("experts", "biv150", "prompt", "peer"))
    return {f.name: digest(f) for f in files}


def settings():
    data = read(HERE / "dispatch.json")
    if not data or not all(re.fullmatch(r"INFINILM_IX_[A-Z0-9_]+", key)
                           and re.fullmatch(r"[a-zA-Z0-9_-]+", val) for key, val in data.items()):
        raise ValueError("invalid operator dispatch table")
    return data


def run(root, lib, args, folder, candidate, *, batch=None, screen=False):
    directory = args.output / folder
    directory.mkdir()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("INFINILM_IX_", "IX_SCREEN_", "INFINILM_NT_"))}
    if candidate:
        env.update(settings())
    env.update(LM_ROOT=str(root), RESULT_DIR=str(directory), MMLU_EXPERT_PARALLEL_SIZE="1",
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(root / "python"), env.get("PYTHONPATH", "")])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(lib), str(root / "python/infinilm/_lib"), env.get("LD_LIBRARY_PATH", "")])
    if batch:
        entry = "baseline-bench-entry.py"
        extra = ["--batch-size", str(batch), "--input-len", "32,1024", "--output-len", "32,1024"]
    else:
        entry = "screen.py" if screen else "mmlu_entry.py"
        extra = ["--bench", "mmlu", "--backend", "infinilm", "--subject", "all", "--split", "test",
                 "--cache-dir", str(args.cache), "--max-new-tokens", "32"]
        if screen:
            env.update(IX_SCREEN_PER_SUBJECT=str(args.per_subject), IX_SCREEN_PAIR=str(int(args.pair)))
        else:
            extra += ["--output-csv", str(directory / "accuracy.csv")]
    cmd = [sys.executable, "-Bu", str(HERE / entry), "--model", str(args.model), *FLAGS, *extra]
    write(directory / "argv.json", cmd)
    print("Starting", folder, flush=True)
    with (directory / "run.log").open("xb") as stream:
        proc = subprocess.run(cmd, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
    (directory / "exit-code.txt").write_text(str(proc.returncode) + "\n")
    if proc.returncode:
        raise RuntimeError(f"failed, inspect {directory / 'run.log'}")
    if batch:
        return metrics.parse_bench((directory / "run.log").read_text(errors="replace"), batch)
    if screen:
        report = read(directory / "diagnostic.json")
        if report["diagnostic_only"] is not True or (directory / "accuracy.json").exists():
            raise RuntimeError("screen cannot be a gate")
        return report
    if read(directory / "effective-config.json") != EFFECTIVE:
        raise RuntimeError("effective MMLU configuration differs from the paired run")
    audit = [sys.executable, "-B", str(HERE / "audit_mmlu_answers.py"), str(directory),
             "--evaluator", str(root / "test/bench/test_benchmark.py"),
             "--output", str(directory / "audit.json")]
    if candidate:
        audit += ["--baseline", str(args.output / "mmlu_reference")]
    subprocess.run(audit, check=True)
    record = read(directory / "accuracy.json")
    return {k: record[k] for k in ("subjects", "total", "correct")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("screen", "evaluate"))
    for name in ("model", "cache", "lib", "output", "reference-root", "reference-lib"):
        p.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=not name.startswith("reference"))
    p.add_argument("--per-subject", type=int, default=4, help="screen only, 0 selects every test example")
    p.add_argument("--pair", action="store_true", help="compare the early screen with full-length generations")
    args = p.parse_args()
    if args.mode == "evaluate" and (not args.reference_root or not args.reference_lib or args.pair):
        p.error("evaluate needs --reference-root and --reference-lib and does not support --pair")
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        p.error("enable Python assertions for validation")
    sides = {"reference": (args.reference_root, args.reference_lib), "candidate": (CANDIDATE, args.lib)}
    validate(CANDIDATE, args.lib, args, True)
    settings()
    if args.mode == "screen":
        args.output.mkdir(parents=True)
        summary = run(CANDIDATE, args.lib, args, "screen", True, screen=True)
        print("DIAGNOSTIC ONLY", json.dumps(summary, indent=2))
        return
    if args.reference_root == CANDIDATE or args.reference_lib == args.lib:
        p.error("use separate reference and candidate checkouts and libraries")
    inputs = {k: validate(*paths, args, k == "candidate") for k, paths in sides.items()}
    args.output.mkdir(parents=True)
    result = {}
    for key, paths in sides.items():
        result[key] = run(*paths, args, "mmlu_" + key, key == "candidate")
    metrics.gate(result["reference"], result["candidate"])
    for key, paths in sides.items():
        rows = []
        for batch in (1, 16):
            if validate(*paths, args, key == "candidate") != inputs[key]:
                raise RuntimeError(f"{key} libraries changed during the paired run")
            rows.extend(run(*paths, args, f"bench_{key}_{batch}", key == "candidate", batch=batch))
        result[key].update(points=rows, sha256=inputs[key])
    report = metrics.compare(result)
    write(args.output / "results.json", result)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
