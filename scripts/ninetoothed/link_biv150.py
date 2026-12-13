"""Link a chosen set of NineToothed kernels into the optional BI-V150 bridge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess


DEFAULTS = {"schedule": "0_1", "gate": "64_1", "activate": "0_1", "down": "64_2",
            "mix": "256_1", "router": "0_1", "vector": "0_1", "delta": "128_1",
            "merge": "256_1", "vocab": "0_2"}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--builds", type=Path, nargs="+", required=True)
    p.add_argument("--base", type=Path, required=True, help="Previous expert library directory")
    p.add_argument("--headers", type=Path, nargs="+", required=True)
    p.add_argument("--tiles", type=Path, help="JSON map from operation to tile_warps")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True)
    variants = DEFAULTS.copy()
    if args.tiles:
        variants.update(json.loads(args.tiles.read_text()))
    assert variants.keys() == DEFAULTS.keys()
    available = {}
    for directory in args.builds:
        manifest = json.loads((directory / "manifest.json").read_text())
        assert not manifest["lower_only"]
        for name, sha in manifest["binaries"].items():
            assert name not in available
            available[name] = directory.resolve() / name, sha
    sources = []
    with (out / "ix5_bindings.h").open("x") as header:
        for kind, settings in variants.items():
            name = f"ix5_{kind}_{settings}"
            d, sha = available[name]
            assert digest(d / "probe.so") == sha
            sources.extend(sorted(f for f in d.glob("*.cpp") if not f.name.endswith(".tmp.cpp")))
            print(f'#include "{d / (name + ".h")}"', file=header)
            print(f'constexpr auto ix5_{kind} = launch_{name};', file=header)
        print("constexpr int ix5_down_width =", int(variants["down"].split("_")[0]), ";", file=header)
    root = Path(__file__).resolve().parents[2]
    sources.append(Path(__file__).with_name("biv150_bridge.cpp").resolve())
    cxx = os.environ.get("CXX", "g++")
    sdk = Path(os.environ.get("COREX_HOME", "/usr/local/corex"))
    incs = [out, root / "csrc/models/qwen3_next", sdk / "include", *args.headers]

    def compile_one(source):
        obj = out / (source.name + ".o")
        subprocess.run([cxx, "-std=c++17", "-O3", "-fPIC", *["-I" + str(d) for d in incs],
                        "-c", str(source), "-o", str(obj)], check=True)
        return str(obj)

    assert len({f.name for f in sources}) == len(sources)
    with ThreadPoolExecutor(args.jobs) as pool:
        objects = list(pool.map(compile_one, sources))
    lib = out / "libinfinilm_nt_biv150.so"
    subprocess.run([cxx, "-shared", "-fPIC", *objects, "-L" + str(args.base), "-linfinilm_nt_experts",
                    "-L" + str(sdk / "lib64"), "-l:libcuda.so.1", "-lcudart", "-Wl,-z,defs",
                    "-Wl,-rpath,$ORIGIN", "-Wl,-soname," + lib.name, "-o", str(lib)], check=True)
    manifest = {"tiles": variants, "sources": {s.name: digest(s) for s in sources},
                "experts": digest(args.base / "libinfinilm_nt_experts.so"), "library": digest(lib)}
    (out / "link.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(lib, digest(lib))


if __name__ == "__main__":
    main()
