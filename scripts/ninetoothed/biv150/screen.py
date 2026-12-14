"""Single-request MMLU screen. Never writes official accuracy files."""
from contextlib import contextmanager, nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time


def stable_letter(text):
    """An append-only suffix cannot change the first, already closed letter.

    Numbers are provisional until EOS or the length cap. An unclosed trailing
    'A' may still become 'Apple'. Use the same Unicode word rules as upstream.
    """
    upper = text.upper()
    match = re.search(r"\b([ABCD])\b", upper)
    if match is not None and match.end() < len(upper):
        return ord(match.group(1)) - ord("A")
    return None


@contextmanager
def finish_closed_letters(engine, reason):
    """Hook just this offline engine. Preserve the native EOS and length path."""
    original = engine._check_request_finished
    saved = vars(engine).get("_check_request_finished")

    def check(request, token_id):
        if original(request, token_id):
            return True
        if stable_letter(request.generated_text) is None:
            return False
        request.finish_reason = reason
        return True

    engine._check_request_finished = check
    try:
        yield
    finally:
        if saved is None:
            del engine._check_request_finished
        else:
            engine._check_request_finished = saved


def select(samples, per_subject):
    """Fixed hash ordering independent of predictions, gold labels and text."""
    if per_subject < 0:
        raise ValueError("negative sample size")
    picked = []
    for name, rows in sorted(samples.items()):
        if per_subject > len(rows):
            raise ValueError(f"subject {name} has only {len(rows)} rows")
        indices = range(len(rows))
        if per_subject:
            def key(idx):
                return hashlib.sha256(f"ix-mmlu-v1/{name}/{idx}".encode()).digest()

            indices = sorted(sorted(indices, key=key)[:per_subject])
        picked.extend((name, idx) for idx in indices)
    return picked


def generate(backend, inputs, sampling, extract, stop_reason, early):
    engine = backend.model.engine
    records = {}
    start = time.perf_counter()
    last = start
    with finish_closed_letters(engine, stop_reason) if early else nullcontext():
        for key, prompt in inputs.items():
            obj, = backend.model.generate(prompts=[prompt], sampling_params=sampling, use_tqdm=False)
            if not obj.finished or len(obj.outputs) != 1 or obj.prompt != prompt:
                raise RuntimeError(f"request mismatch at {key}")
            item = obj.outputs[0]
            if not 0 < len(item.token_ids) <= 32:
                raise RuntimeError(f"unexpected length at {key}")
            pred = extract(item.text)
            stopped = item.finish_reason == stop_reason
            if stopped and (not early or pred is None or stable_letter(item.text) != pred):
                raise RuntimeError(f"unsafe stop at {key}")
            records[key] = (pred, item.text, len(item.token_ids), stopped)
            if time.perf_counter() - last >= 30:
                last = time.perf_counter()
                print("diagnostic", len(records), "/", len(inputs), flush=True)
    return records, time.perf_counter() - start


def main():
    import torch  # Initialize the vendor runtime before the extension.
    import infinilm
    from infinilm.llm.request import FinishReason

    start = time.perf_counter()
    out = Path(os.environ["RESULT_DIR"])
    if (out / "accuracy.json").exists() or (out / "diagnostic.json").exists():
        raise ValueError("use an empty diagnostic directory")
    root = Path(os.environ["LM_ROOT"])
    if os.environ.get("MMLU_EXTRA_PACKAGES"):
        sys.path.append(os.environ["MMLU_EXTRA_PACKAGES"])
    sys.path.insert(0, str(root / "test/bench"))
    path = root / "test/bench/test_benchmark.py"
    spec = importlib.util.spec_from_file_location("upstream_mmlu", path)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    cfg = benchmark.BaseConfig()
    if (cfg.tp, cfg.bench, cfg.max_new_tokens, cfg.enable_graph, cfg.enable_paged_attn, cfg.attn,
            cfg.backend, cfg.num_samples) != (8, "mmlu", 32, False, True, "flash-attn", "infinilm", None):
        raise ValueError("unrecognized MMLU config")
    samples = benchmark.load_dataset_samples(cfg)
    expected = json.loads((Path(cfg.cache_dir) / "manifest.json").read_text())["subjects"]
    if {k: len(v) for k, v in samples.items()} != expected or len(samples) != 57 or sum(expected.values()) != 14042:
        raise RuntimeError("incomplete test set")
    ids = select(samples, int(os.environ["IX_SCREEN_PER_SUBJECT"]))
    original = infinilm.LLM

    def build(*args, **kwargs):
        if kwargs["max_batch_size"] != 1 or kwargs["block_size"] != 256 or kwargs["num_blocks"] != 128:
            raise ValueError("unexpected MMLU backend")
        kwargs.update(enable_prefix_caching=False, moe_ep_size=1, moe_ep_backend="disabled")
        return original(*args, **kwargs)

    infinilm.LLM = build
    try:
        backend = benchmark.InfiniLMBenchmark(cfg.model, cfg.get_device_str(cfg.device), cfg.tp, cfg.bench,
                                               cfg.enable_paged_attn, cfg.enable_graph, cfg.attn)
    finally:
        infinilm.LLM = original
    inputs = {}
    for key in ids:
        row = samples[key[0]][key[1]]
        inputs[key] = backend.render_input_content(row["question"], row["choices"])
    sampling = infinilm.SamplingParams(max_tokens=32, temperature=1.0, top_k=1, top_p=1.0)
    backend.model.generate(prompts=inputs[ids[0]], sampling_params=sampling, use_tqdm=False)
    summary = dict(diagnostic_only=True, questions=len(ids), modes={},
                   question_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                   prompt_sha256=hashlib.sha256(json.dumps(list(inputs.values())).encode()).hexdigest())
    full = None
    for mode in (("1-full", "1-early") if os.environ.get("IX_SCREEN_PAIR") == "1" else ("1-early",)):
        rows, seconds = generate(backend, inputs, sampling, benchmark.extract_answer_mmlu,
                                 FinishReason.STOP, mode == "1-early")
        summary["modes"][mode] = dict(
            seconds=seconds, generated=sum(v[2] for v in rows.values()), stopped=sum(v[3] for v in rows.values()),
            correct=sum(v[0] == samples[s][i]["answer"] for (s, i), v in rows.items()),
            unparsed=sum(v[0] is None for v in rows.values()))
        if mode == "1-full":
            full = rows
        elif full is not None:
            summary["changed_predictions"] = sum(full[k][0] != rows[k][0] for k in ids)
            summary["nonprefix"] = sum(not full[k][1].startswith(rows[k][1]) for k in ids)
    summary["job_s"] = time.perf_counter() - start
    print("DIAGNOSTIC ONLY", json.dumps(summary), flush=True)
    (out / "diagnostic.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary.get("changed_predictions") or summary.get("nonprefix"):
        raise RuntimeError("screen differs from full-length inference")


if __name__ == "__main__":
    main()
