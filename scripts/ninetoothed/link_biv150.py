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


def bind_small(header, schedule, available, sources, static=None):
    # Generate a shape-exact switch. Integer shape checks and the manifest
    # lookup also prevent injecting arbitrary expressions into the C++ file.
    for name in ("ix5_pack_0_2", "ix5_unpack_0_2"):
        d, expected = available[name]
        if digest(d / "probe.so") != expected:
            raise ValueError(name)
        sources.extend(sorted(p for p in d.glob("*.cpp") if not p.name.endswith(".tmp.cpp")))
        print(f'#include "{d / (name + ".h")}"', file=header)
        print(f'constexpr auto ix5_{name.split("_")[1]} = launch_{name};', file=header)
    dense, shared = [], []
    used = set()
    for tag, name in sorted(schedule.items()):
        kind, *shape = tag.split("_")
        dims = tuple(map(int, shape))
        if dims not in ((1,), (16,)) and (len(dims) != 3 or dims[0] not in (1, 16)):
            raise ValueError(tag)
        n = dims[0]
        if kind == "dense":
            _, d, k = dims
            if (d, k) not in ((1544, 2048), (1536, 2048), (672, 2048),
                               (2048, 512), (2048, 64), (18992, 2048)):
                raise ValueError(tag)
            allowed = {"mv" + str(k)}
            if n == 16:
                allowed.add("mm" + str(k))
            elif static and static.get(tag) == name and (d, k) != (2048, 64):
                allowed.add("row" + str(d))
            dense.append((n, d, k, name))
        elif kind == "shared" and len(dims) == 1:
            allowed = {"sharedv"} if n == 1 else {"sharedv", "sharedm"}
            shared.append((n, name))
        else:
            raise ValueError(tag)
        if name.split("_")[1] not in allowed:
            raise ValueError(f"incompatible small tile {tag}/{name}")
        if name in used:
            continue
        used.add(name)
        folder, expected = available[name]
        if digest(folder / "probe.so") != expected:
            raise ValueError(name)
        sources.extend(sorted(p for p in folder.glob("*.cpp") if not p.name.endswith(".tmp.cpp")))
        print(f'#include "{folder / (name + ".h")}"', file=header)
    print("#define INFINILM_IX_SMALL_LINKED 1", file=header)
    print("using DenseFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor,"
          " NineToothedTensor, NineToothedTensor);", file=header)
    print("using SharedFn = NineToothedResult (*)(NineToothedStream, NineToothedTensor,"
          " NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor,"
          " NineToothedTensor);", file=header)
    print("inline DenseFn dense_fn(int n, int d, int k) {", file=header)
    for n, d, k, name in dense:
        print(f"    if (n == {n} && d == {d} && k == {k}) return launch_{name};", file=header)
    print("    return nullptr;\n}", file=header)
    print("inline SharedFn shared_fn(int n) {", file=header)
    for n, name in shared:
        print(f"    if (n == {n}) return launch_{name};", file=header)
    print("    return nullptr;\n}", file=header)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--builds", type=Path, nargs="+", required=True)
    p.add_argument("--base", type=Path, required=True, help="Previous expert library directory")
    p.add_argument("--headers", type=Path, nargs="+", required=True)
    p.add_argument("--tiles", type=Path, help="JSON map from operation to tile_warps")
    p.add_argument("--split", type=Path, help="Complete matched-expert gate timing log")
    p.add_argument("--codec", type=Path, help="Verified compression probe or explicit tile schedule")
    p.add_argument("--heads", type=Path, help="Successful measure_heads.py log with selected launches")
    p.add_argument("--small", type=Path, help="Explicitly selected small GEMM winners")
    p.add_argument("--tails", help="explicitly selected packed final-row gather kernel")
    p.add_argument("--single-reference", type=Path, help="Deployed bridge and InfiniOps directory")
    p.add_argument("--row-profile", type=Path, help="One-token BF16-equivalent matrix-vector probe")
    p.add_argument("--expert-profile", type=Path, help="Verified one-token gate and down projection pair")
    p.add_argument("--profiles", nargs="*", type=Path,
                   help="Verified split, scan, RMSNorm and wider expert logs. No paths links a fallback table.")
    p.add_argument("--head-profile", type=Path, nargs=3, metavar=("LOG", "DEPLOYMENT", "DRIVER"),
                   help="verified one-row temporal/recurrent profile, reference directory and native harness")
    p.add_argument("--stream-profile", type=Path, nargs=3, metavar=("LOG", "DEPLOYMENT", "DRIVER"),
                   help="verified fused one-row projection, old provider and native timing harness")
    p.add_argument("--input-packet", action="store_true", help="link packed signed input expansion")
    p.add_argument("--long-prefill", action="store_true",
                   help="test up to 8192 packed tokens with 17..64 independent requests")
    p.add_argument("--packed64", action="store_true", help="also link the 33..64 request boundary tiles")
    p.add_argument("--packed32", action="store_true", help="extend the private TP8 bridge to 17..32 requests")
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
    small = json.loads(args.small.read_text()) if args.small else None
    split = {}
    if args.split:
        result = json.loads(args.split.read_text().splitlines()[-1])
        name = result["best"]
        if not result.get("complete") or not name.startswith("ix5_sgate_"):
            raise ValueError("no verified improvement for matched routes")
        n = int(name.split("_")[2]) // 10000
        if n not in (2, 4, 8):
            raise ValueError(name)
        split = dict(sgate=name, sact=f"ix5_sact_{n * 10000}_1")
    codec = {}
    if args.codec:
        result = json.loads(args.codec.read_text().strip().splitlines()[-1])
        codec = result["schedule"]
        if set(codec) != {"diff", "encode", "decode"}:
            raise ValueError("incomplete codec schedule")
        width = int(codec["diff"].split("_")[2])
        if width not in (32, 64, 128, 256):
            raise ValueError("invalid block length")
        for kind, name in codec.items():
            if not name.startswith(f"ix5_{kind}_{width}_"):
                raise ValueError("incompatible block layouts")
    heads = {}
    if args.heads:
        result = json.loads(args.heads.read_text().splitlines()[-1])
        if not result.get("complete") or set(result["schedule"]) != {"qk", "attngate", "select", "finish"}:
            raise ValueError("incomplete head probe")
        heads = result["schedule"]
    tuned = None
    static = {}
    if args.profiles is not None:
        from biv150_tuning import emit_tuning, read_profiles
        tuned = read_profiles(args.profiles, available, digest(args.base / "libinfinilm_nt_experts.so"))
    if args.row_profile or args.expert_profile:
        from biv150_single import override
        if not args.single_reference or not small or not tuned:
            raise ValueError("missing reference or dispatch table for static tiles")
        before = small.copy()
        override(args.single_reference, args.row_profile, args.expert_profile, available, small, tuned)
        static = {k: v for k, v in small.items() if before.get(k) != v}
    if args.long_prefill and not args.packed64:
        raise ValueError("long prefill requires packed64")
    if args.packed64 and not args.packed32:
        raise ValueError("packed64 requires a checked packed32 setup")
    if args.packed32 and (not args.profiles or not heads or not args.tails):
        raise ValueError("packed 32 requires the tuned bridge, gated norm and packed tails")
    head_pair = None
    if args.head_profile:
        from biv150_single import checked_heads
        if not tuned or not heads or variants["delta"] != "128_1":
            raise ValueError("sharing requires the original measured convolution and recurrence")
        head_pair = checked_heads(*args.head_profile, available, tuned)
    stream = None
    if args.stream_profile:
        from biv150_single import checked_stream
        if not args.row_profile or variants["delta"] != "128_1":
            raise ValueError("stream requires the measured static row and separate DeltaNet provider")
        stream = checked_stream(*args.stream_profile, available, small)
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
        if small is not None:
            bind_small(header, small, available, sources, static)
        if split:
            for kind, name in sorted(split.items()):
                d, sha = available[name]
                if digest(d / "probe.so") != sha:
                    raise ValueError(name)
                sources.extend(sorted(f for f in d.glob("*.cpp") if not f.name.endswith(".tmp.cpp")))
                print(f'#include "{d / (name + ".h")}"', file=header)
                print(f'constexpr auto ix5_{kind} = launch_{name};', file=header)
            print("constexpr int ix5_split_count =", n, ";", file=header)
            print("#define INFINILM_IX_SPLIT_GATE 1", file=header)
        if codec:
            for kind, name in sorted(codec.items()):
                d, sha = available[name]
                if digest(d / "probe.so") != sha:
                    raise ValueError(name)
                sources.extend(sorted(f for f in d.glob("*.cpp") if not f.name.endswith(".tmp.cpp")))
                print(f'#include "{d / (name + ".h")}"', file=header)
                print(f'constexpr auto ix5_{kind} = launch_{name};', file=header)
            print("constexpr int ix5_codec_width =", int(codec["diff"].split("_")[2]), ";", file=header)
            print("#define INFINILM_IX_CODEC_LINKED 1", file=header)
        if args.tails:
            name = args.tails
            if not name.startswith("ix5_tails_") or name not in available:
                raise ValueError("unknown packed-tail kernel")
            d, sha = available[name]
            if digest(d / "probe.so") != sha:
                raise ValueError("changed packed-tail library")
            sources.extend(sorted(f for f in d.glob("*.cpp") if not f.name.endswith(".tmp.cpp")))
            print(f'#include "{d / (name + ".h")}"', file=header)
            print(f"constexpr auto ix5_tails = launch_{name};", file=header)
            print("#define INFINILM_IX_TAILS_LINKED 1", file=header)
        if heads:
            for kind, name in sorted(heads.items()):
                d, sha = available[name]
                if not name.startswith(f"ix5_{kind}_") or digest(d / "probe.so") != sha:
                    raise ValueError(name)
                sources.extend(sorted(f for f in d.glob("*.cpp") if not f.name.endswith(".tmp.cpp")))
                print(f'#include "{d / (name + ".h")}"', file=header)
                print(f'constexpr auto ix5_{kind} = launch_{name};', file=header)
            width = int(heads["select"].split("_")[2])
            if width not in (512, 1024, 2048, 4096) or heads["finish"] != f"ix5_finish_{width}_1":
                raise ValueError("incompatible vocabulary partials")
            print("constexpr int ix5_logits_width =", width, ";", file=header)
            print("#define INFINILM_IX_HEADS_LINKED 1", file=header)
        if head_pair:
            for kind, name in head_pair.items():
                d, sha = available[name]
                if digest(d / "probe.so") != sha:
                    raise ValueError("changed head statistics kernels")
                sources.extend(sorted(f for f in d.glob("*.cpp") if not f.name.endswith(".tmp.cpp")))
                print(f'#include "{d / (name + ".h")}"', file=header)
                print(f"constexpr auto ix5_{kind} = launch_{name};", file=header)
            print("#define INFINILM_IX_SHARED_HEADS_LINKED 1", file=header)
        if stream:
            d, sha = available[stream]
            if digest(d / "probe.so") != sha:
                raise ValueError("changed stream projection")
            sources.extend(sorted(f for f in d.glob("*.cpp") if not f.name.endswith(".tmp.cpp")))
            print(f'#include "{d / (stream + ".h")}"', file=header)
            print(f"constexpr auto ix5_statev = launch_{stream};", file=header)
            print("#define INFINILM_IX_STREAM_LINKED 1", file=header)
        if args.input_packet:
            name = "ix5_expandids_256_1"
            d, sha = available[name]
            if digest(d / "probe.so") != sha:
                raise ValueError("changed input expansion library")
            sources.extend(sorted(f for f in d.glob("*.cpp") if not f.name.endswith(".tmp.cpp")))
            print(f'#include "{d / (name + ".h")}"', file=header)
            print(f"constexpr auto ix5_expandids = launch_{name};", file=header)
            print("#define INFINILM_IX_INPUT_LINKED 1", file=header)
        if args.profiles is not None:
            if tuned.get("picks") and variants["vector"] != "0_1":
                raise ValueError("wrong router baseline for first-index profiles")
            if tuned.get("gemv") and (not small or small.get("shared_1") != "ix5_sharedv_32_2"):
                raise ValueError("mismatched shared branch for single-row expert profile")
            emit_tuning(header, tuned, available, sources, split, packed32=args.packed32,
                        packed64=args.packed64, long_prefill=args.long_prefill)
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
    manifest = {"tiles": variants, "small": small, "heads": heads, "split": split,
                "codec": codec, "tails": args.tails, "tuned": tuned, "sources": {s.name: digest(s) for s in sources},
                "experts": digest(args.base / "libinfinilm_nt_experts.so"), "library": digest(lib)}
    if head_pair:
        manifest["head_pair"] = head_pair
        manifest["head_profile"] = digest(args.head_profile[0])
    if stream:
        manifest["stream"] = stream
        manifest["stream_profile"] = digest(args.stream_profile[0])
    if args.input_packet:
        manifest["input_packet"] = "ix5_expandids_256_1"
    if args.packed32:
        manifest["packed32"] = True
    if args.packed64:
        manifest["packed64"] = True
    if args.long_prefill:
        manifest["packed_limit"] = 8192
    (out / "link.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(lib, digest(lib))


if __name__ == "__main__":
    main()
