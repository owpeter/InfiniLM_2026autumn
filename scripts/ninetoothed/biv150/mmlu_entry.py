"""Run the official evaluator with explicit Qwen3-Next cache compatibility.

Question rendering, generation, answer extraction and scoring remain upstream.
The same adapter must be used for the baseline and all candidate implementations.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch  # Initialize linked MetaX/Torch providers before native loading.
import infinilm

if os.environ.get("MMLU_EXTRA_PACKAGES"):
    sys.path.append(os.environ["MMLU_EXTRA_PACKAGES"])
root = Path(os.environ.get("LM_ROOT", "/src/InfiniLM"))
sys.path.insert(0, str(root / "test/bench"))
spec = importlib.util.spec_from_file_location("official_mmlu", root / "test/bench/test_benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
output = Path(os.environ["RESULT_DIR"])
output.mkdir(parents=True, exist_ok=True)

original_llm = infinilm.LLM


def compatible_llm(*args, **kwargs):
    # The official backend does not forward the CLI flag, but Next rejects
    # its default True. Do not otherwise change the model or benchmark.
    kwargs["enable_prefix_caching"] = False
    print("[evaluation-adapter] enable_prefix_caching=False", flush=True)
    # The official MMLU backend omits EP while examples/bench.py auto-selects
    # it. The default here preserves every earlier official evaluation.
    requested_ep = os.environ.get("MMLU_EXPERT_PARALLEL_SIZE")
    if requested_ep is not None:
        ep = int(requested_ep)
        assert ep in (1, kwargs["tensor_parallel_size"])
        kwargs.update(moe_ep_size=ep, moe_ep_backend="disabled" if ep == 1 else "local_allreduce")
    model = original_llm(*args, **kwargs)
    config = model.config
    effective = {name: getattr(config, name) for name in (
        "tensor_parallel_size", "pipeline_parallel_size", "moe_ep_backend", "moe_ep_size",
        "cache_type", "block_size", "enable_graph", "attn_backend", "enable_prefix_caching")}
    print("[effective-config]", json.dumps(effective), flush=True)
    (output / "effective-config.json").write_text(json.dumps(effective, indent=2) + "\n")
    return model


infinilm.LLM = compatible_llm
original_load = benchmark.load_dataset_samples
original_evaluate = benchmark.evaluate_samples
results = []


def checked_load(cfg):
    samples = original_load(cfg)
    manifest = json.loads((Path(cfg.cache_dir) / "manifest.json").read_text())
    expected = manifest["subjects"]
    if cfg.num_samples is None:
        assert {k: len(v) for k, v in samples.items()} == expected, "Incomplete MMLU test set"
        assert sum(map(len, samples.values())) == 14042
    else:
        print("[evaluation-adapter] SMOKE TEST ONLY, not a full correctness gate", flush=True)
    return samples


def recorded_evaluate(*args, **kwargs):
    result = original_evaluate(*args, **kwargs)
    (output / (result["subject"] + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    results.append(result)
    return result


benchmark.load_dataset_samples = checked_load
benchmark.evaluate_samples = recorded_evaluate
benchmark.main()
correct = sum(r["correct"] for r in results)
total = sum(r["total"] for r in results)
(output / "accuracy.json").write_text(json.dumps({
    "correct": correct, "total": total, "accuracy": correct / total,
    "subjects": len(results), "full_test_set": total == 14042 and len(results) == 57,
}, indent=2) + "\n")
