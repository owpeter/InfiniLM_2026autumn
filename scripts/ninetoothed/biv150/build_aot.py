"""Rebuild the selected Qwen3-Next/BI-V150 NineToothed specializations offline.

The table fixes layouts, contraction passes and launch parameters. Each real
compilation has its own Python process, as in the individual operator checks.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
from string import Template
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
LM = HERE.parents[2]
INDEXED = "ssa.triton.indexed_recurrence"
CXX = os.environ.get("CXX", "g++")
SDK = Path(os.environ.get("COREX_HOME", "/usr/local/corex"))
EXTRAS = ("ix5_pmix_20256_2", "ix5_psame_1024_2", "ix5_peernorm_2048_8")
PITCH = {"sum8": 32768, "bulk8": 1048576}
GROUP_STRIDES = {
    "gate": [[2048, 1], [262144, 2048, 1], [1], [1], [1], [64, 1]],
    "down": [[64, 1], [131072, 64, 1], [1], [1], [1024, 1]],
    "sum": [[1024, 1], [10, 1], [10, 1], [2048, 1]],
}


# The six measured prompt projections predate the generalized masks and
# indexed load rewrites. Only those AOT jobs use these exact ancestor trees.
PROMPT_SOURCE = "src/ninetoothed/ops/moe_fused_dense/ix_prompt.py"
PROMPT_PINS = (
    (("pgate", "pdown"), "fd058460ad769ae5c78fa40aa427004604ebf1ea",
     "9789cc9bb1577ad47b9370ce727226d396ccfa549f4a55a778f652103efe9a2a",
     "acbd46106279263c816403185cc79151caa2bdde"),
    (("pactive",), "b4b085df7960e334a2db6dbcabd0a100eeac9619",
     "8793735dc3486c04add9638d2789eced77fa4cd7e086cde63c50e54beedfaab1",
     "19bf21b25b713b5bd4402836e6dde639bb078dfe"),
)


def prompt_sources(ops, nt, out):
    """Materialize local Git objects without changing either working tree."""
    sources = {}
    for kinds, op_rev, expected, nt_rev in PROMPT_PINS:
        root = out / "prompt-sources" / op_rev
        for repo, rev, path in ((ops, op_rev, PROMPT_SOURCE), (nt, nt_rev, "src/ninetoothed")):
            git = ["git", "--no-replace-objects", "-C", str(repo)]
            if subprocess.call([*git, "merge-base", "--is-ancestor", rev, "HEAD"]):
                raise ValueError(f"{repo} requires the full branch history including {rev}")
            data = subprocess.check_output([*git, "archive", "--format=tar", rev, "--", path])
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                archive.extractall(root if rev == op_rev else root / "compiler", filter="data")
        if digest(root / PROMPT_SOURCE) != expected:
            raise ValueError(f"unexpected prompt operator at {op_rev}")
        sources.update(dict.fromkeys(kinds, root))
    return sources


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def requested(header):
    text = (HERE / header).read_text(encoding="utf8")
    names = re.findall(r'^#include "(\w+)/\1\.h"$', text, re.MULTILINE)
    if not names or len(set(names)) != len(names) or len(names) != text.count("#include"):
        raise ValueError(f"unrecognized binding in {header}")
    return names


def schedule(bulk):
    selected = json.loads((HERE / "kernels.json").read_text())
    core, prompt = requested("ix5_bindings.h"), requested("plans.inc")
    required = {k for k in core + prompt if k.startswith("ix5_")} | set(EXTRAS)
    if required != selected.keys():
        raise ValueError(f"inconsistent launch table: {required ^ selected.keys()}")
    targets = dict.fromkeys(core + prompt, "aot")
    targets.update(dict.fromkeys(EXTRAS, "extras"))
    for name in prompt:
        if name in selected:
            continue
        match = re.fullmatch(r"ix4_(gate|down|sum)_m(\d+)t(\d+)w(\d+)", name)
        op = match[1]
        selected[name] = dict(source="grouped.py.in", op=op, rows=int(match[2]),
                              tile=int(match[3]), warps=int(match[4]), stages=1,
                              strides=GROUP_STRIDES[op], indexed={"max_block_elements": 8192})
    for group in (("sum8", "bulk8") if bulk else ("sum8",)):
        for tile, warps in ((64, 1), (128, 1), (256, 1), (512, 1), (512, 2), (1024, 2)):
            name = f"{group}_{tile}_{warps}"
            selected[name] = dict(source="iluvatar_small/peer.py", op="sum8", tile=tile,
                                  warps=warps, stages=1, strides=[[PITCH[group], 1], [1]],
                                  indexed={"max_block_elements": 16384})
            targets[name] = group
    return selected, targets, core, prompt


def load_operator(source, op, call):
    spec = importlib.util.spec_from_file_location(source.stem, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.premake(op, *call)


def generate(ops, directory, name, kernel, lower):
    import torch  # Load the vendor runtime before Triton.
    import ninetoothed as nt
    from ninetoothed.compiler.passes import default_spec

    directory.mkdir()
    op, tile = kernel["op"], kernel["tile"]
    if name.startswith("ix4_"):
        src = directory / "kernel.py"
        code = Template((HERE / "grouped.py.in").read_text()).substitute(
            M=kernel["rows"], K=tile if op == "gate" else 64,
            N=tile if op == "down" else 64, S=tile if op == "sum" else 256)
        src.write_text(code)
        args = load_operator(src, op, ())
    else:
        args = load_operator(ops / kernel["source"], op, (tile,))
    strides = {t.stride_string(i): s for t, dims in zip(args[2], kernel["strides"], strict=True)
               for i, s in enumerate(dims) if s is not None}
    launch = dict(num_warps=kernel["warps"], num_stages=kernel["stages"])
    options = dict(backend="triton", kernel_name=name)
    if kernel["indexed"] is not None:
        passes = default_spec("triton").passes
        options.update(pipeline=(*passes[:-1], INDEXED, passes[-1]),
                       pass_options={INDEXED: kernel["indexed"]})
    if lower:
        from ninetoothed.compiler import lower as lower_kernel
        code = lower_kernel(*args, **options, **launch, max_num_configs=1).primary_source
        ast.parse(code)
        (directory / "lowered.py").write_text(code, encoding="utf8")
        return
    config = dict(launch, specialization_values=strides)
    nt.build(lambda: args, (((), {}, config),), caller="cuda", output_dir=directory,
             lazy=False, **options)
    if not (directory / (name + ".h")).is_file():
        raise RuntimeError(f"no header for {name}")


def compile_sources(directory, includes):
    sources = sorted(s for s in directory.glob("*.cpp") if not s.name.endswith(".tmp.cpp"))
    if not sources:
        raise RuntimeError(f"no generated wrappers in {directory}")
    subprocess.run([CXX, "-std=c++17", "-O3", "-fPIC", *includes, "-c", *sources],
                   cwd=directory, check=True)
    return [s.with_suffix(".o") for s in sources]


def write_tables(args, ops, targets, core, prompt):
    aot = args.out / "aot"
    shutil.copyfile(HERE / "plans.inc", aot / "plans.inc")
    from ninetoothed.backends.materializers.cpp import write_header
    write_header(aot)
    includes = [f"-I{p}" for p in (aot, HERE, LM / "csrc/models/qwen3_next",
                                    SDK / "include", args.out / "experts")]
    objects = {}

    def compile_one(name):
        group = targets[name]
        directory = args.out / group / name
        built = compile_sources(directory, includes)
        if group != "aot":
            subprocess.run([CXX, "-shared", "-fPIC", *built, "-l:libcuda.so.1", "-lcudart",
                            "-Wl,-z,defs", "-o", directory / "probe.so"], check=True)
        return name, built

    with ThreadPoolExecutor(args.jobs) as workers:
        objects.update(workers.map(compile_one, targets))
    for group in sorted(set(targets.values()) - {"aot"}):
        root = args.out / group
        meta = dict(lower_only=False, binaries={k: digest(root / k / "probe.so")
                                                for k, g in targets.items() if g == group})
        if group in PITCH:
            meta.update(pitch=PITCH[group], source=digest(ops / "iluvatar_small/peer.py"))
        (root / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    (aot / "objects.txt").write_text("".join(f"{obj}\n" for k in prompt for obj in objects[k]))
    lib = aot / "libinfinilm_nt_biv150.so"
    subprocess.run([CXX, "-std=c++17", "-O3", "-fPIC", "-shared", *includes,
                    HERE.parent / "biv150_bridge.cpp", *(obj for k in core for obj in objects[k]),
                    f"-L{args.out / 'experts'}", "-linfinilm_nt_experts", f"-L{SDK / 'lib64'}",
                    "-l:libcuda.so.1", "-lcudart", "-Wl,-z,defs", "-Wl,-rpath,$ORIGIN",
                    "-Wl,-soname," + lib.name, "-o", lib], check=True)
    print(lib.name, digest(lib))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ops", type=Path, help="matching InfiniOps checkout")
    p.add_argument("out", type=Path, help="isolated build directory")
    p.add_argument("--nt", type=Path, help="full NineToothed checkout")
    p.add_argument("--bulk", action="store_true")
    p.add_argument("--lower-only", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--one", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.jobs < 1 or (not args.lower_only and os.getenv("CUDA_VISIBLE_DEVICES") != ""):
        p.error("use positive jobs and hide GPUs during AOT compilation")
    args.out = args.out.resolve()
    ops = args.ops.resolve() / "src/ninetoothed/ops"
    kernels, targets, core, prompt = schedule(args.bulk)
    if args.one:
        generate(ops, args.out / targets[args.one] / args.one, args.one,
                 kernels[args.one], args.lower_only)
        return
    for group in sorted(set(targets.values())):
        (args.out / group).mkdir(parents=True)

    if not args.nt:
        p.error("--nt must point at the full NineToothed checkout")
    pinned = prompt_sources(args.ops, args.nt, args.out)

    def child(name):
        root = pinned.get(kernels[name]["op"])
        env = os.environ.copy()
        if root:
            env["PYTHONPATH"] = os.pathsep.join([str(root / "compiler/src"), env.get("PYTHONPATH", "")])
            env["NINETOOTHED_CACHE_DIR"] = str(root / "nt-cache")
            env["TRITON_CACHE_DIR"] = str(root / "triton-cache")
        cmd = [sys.executable, "-B", __file__, str(root or args.ops), str(args.out), "--one", name]
        if args.lower_only:
            cmd.append("--lower-only")
        if args.bulk:
            cmd.append("--bulk")
        log = args.out / targets[name] / (name + ".log")
        with log.open("x") as file:
            if subprocess.run(cmd, env=env, stdout=file, stderr=subprocess.STDOUT).returncode:
                raise RuntimeError(f"failed compiling {name}, see {log}")
        print(name, flush=True)

    if args.lower_only:
        for name, group in targets.items():
            if kernels[name]["op"] in pinned:
                child(name)
            else:
                generate(ops, args.out / group / name, name, kernels[name], True)
    else:
        with ThreadPoolExecutor(args.jobs) as workers:
            list(workers.map(child, targets))
        import torch
        write_tables(args, ops, targets, core, prompt)
    print("checked", len(kernels), "specializations")


if __name__ == "__main__":
    main()
