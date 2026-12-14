"""Bind the fixed launcher tables to the local build for independent operator tests."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from build_aot import HERE, digest, requested


def verify_table():
    profile = json.loads((HERE / "selections.json").read_text())
    names = set(re.findall(r'"(ix5_\w+)"', json.dumps(profile)))
    names.update(f"ix5_{op}_{tile}" for op, tile in profile["tiles"].items())
    names.update(("ix5_pack_0_2", "ix5_unpack_0_2"))
    if profile["packed32"]:
        names.update(("ix5_drange32_16_2", "ix5_pconv32_2128_1"))
    expected = set(requested("ix5_bindings.h"))
    if names != expected:
        raise ValueError(f"unexpected core launches: {names ^ expected}")
    return profile


def record(out):
    profile = verify_table()
    directory = out / "aot"
    core = directory / "libinfinilm_nt_biv150.so"
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", core], text=True)
    names = set(requested("ix5_bindings.h"))
    if not all(re.search(rf" T launch_{name}$", symbols, re.M) for name in names):
        raise ValueError("missing NineToothed launches in the model bridge")
    sources = [HERE.parent / "biv150_bridge.cpp"]
    for name in names:
        sources.extend(path for path in (directory / name).glob("*.cpp")
                       if not path.name.endswith(".tmp.cpp"))
    fingerprints = {s.name: digest(s) for s in sorted(sources)}
    if len(sources) != len(fingerprints):
        raise ValueError("duplicate wrapper sources")
    profile.update(library=digest(core), experts=digest(out / "experts/libinfinilm_nt_experts.so"),
                   sources=fingerprints, bindings=digest(HERE / "ix5_bindings.h"),
                   parameters=digest(HERE / "kernels.json"))
    dest = directory / "link.json"
    if dest.exists() and json.loads(dest.read_text()) != profile:
        raise ValueError("stale bridge metadata, use a clean build directory")
    dest.write_text(json.dumps(profile, indent=2) + "\n")
    print(len(names), "verified launches", profile["library"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    record(p.parse_args().out)
