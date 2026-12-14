"""Materialize the pinned official MMLU test split for InfiniLM's cache loader."""
import argparse
import hashlib
import json
from pathlib import Path

from datasets import Dataset
import pyarrow.parquet as pq

REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    sha = hashlib.sha256(args.parquet.read_bytes()).hexdigest()
    if sha != "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7":
        raise ValueError("test split differs from the measured revision")
    args.cache.mkdir(parents=True, exist_ok=False)
    table = pq.read_table(args.parquet)
    data = Dataset(table)
    subjects = sorted(set(data["subject"]))
    assert len(data) == 14042, len(data)
    assert len(subjects) == 57, len(subjects)
    counts = {}
    for subject in subjects:
        indices = [i for i, name in enumerate(data["subject"]) if name == subject]
        subset = data.select(indices).flatten_indices()
        dest = args.cache / "cais___mmlu" / subject / "pinned-test"
        subset.save_to_disk(str(dest))
        # Official loader chooses Arrow files whose name includes 'test'.
        for arrow in dest.glob("*.arrow"):
            arrow.rename(arrow.with_name("test-" + arrow.name))
        counts[subject] = len(subset)
    manifest = {
        "source": "cais/mmlu", "revision": REVISION, "split": "test",
        "sha256": sha,
        "total": len(data), "subjects": counts,
    }
    (args.cache / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
