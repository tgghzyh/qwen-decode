"""Compare packed weight formats under the same workload and across a fixed token history."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import numpy as np
from transformers import AutoTokenizer

from export import export_dtype

# A small, fixed bilingual probe for numerical drift. Tokenization is per model.
PROBE = (
    "When water freezes, its molecules form a crystal structure. "
    "The capital of Japan is Tokyo. A triangle has three sides. "
    "In a decoder, the key and value cache stores activations from earlier positions. "
    "A train leaves the station at noon and arrives two hours later. "
    "春天的雨过后，山坡上的小草开始发芽。判断程序是否正确，需要在相同输入下比较输出。"
)


def invoke(engine, backend, policy, model, tokens, options):
    command = [str(engine.resolve()), "--backend", backend, "--matvec", policy,
               "--model", str(model), "--tokens", "-", *options]
    output = subprocess.run(command, input=",".join(map(str, tokens)) + "\n",
                            text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(output.stdout)


def negative_log_likelihood(row, target):
    peak = float(row.max())
    return peak - float(row[target]) + np.log(np.exp(row - peak).sum(dtype=np.float64))


def distribution_drift(reference, observed, tokens):
    if reference.shape != observed.shape:
        raise ValueError("logit shapes differ")
    top1_matches = 0
    absolute_sum = max_error = nll_reference = nll_observed = 0.0
    for index, (ref, test) in enumerate(zip(reference, observed)):
        if not np.isfinite(ref).all() or not np.isfinite(test).all():
            raise ValueError("non-finite logits")
        delta = np.abs(test - ref)
        absolute_sum += delta.sum(dtype=np.float64)
        max_error = max(max_error, float(delta.max()))
        top1_matches += int(ref.argmax() == test.argmax())
        if index + 1 < len(tokens):
            target = tokens[index + 1]
            nll_reference += negative_log_likelihood(ref, target)
            nll_observed += negative_log_likelihood(test, target)
    return {"positions": len(tokens), "top1_agree": top1_matches,
            "mean_abs_logit_delta": float(absolute_sum / reference.size),
            "max_abs_logit_delta": max_error,
            "next_token_mean_nll_delta": float((nll_observed - nll_reference) / (len(tokens) - 1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    for dtype in ("fp32", "fp16", "int8"):
        parser.add_argument("--" + dtype, type=Path, help="packed checkpoint of this type")
    parser.add_argument("--backend", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--matvec", default="auto", choices=["auto", "native"])
    parser.add_argument("--timings-only", action="store_true")
    parser.add_argument("--generate", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    weights = {t: getattr(args, t) for t in ("fp32", "fp16", "int8") if getattr(args, t)}
    if not weights or (not args.timings_only and "fp32" not in weights):
        parser.error("supply checkpoints, including --fp32 for the drift measurement")
    if args.generate < 2 or args.repeat < 1:
        parser.error("generation requires at least two tokens and one repeat")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    ids = tokenizer.encode(PROBE, add_special_tokens=True)
    if len(ids) < 32:
        raise ValueError("expected at least 32 probe tokens")
    vocab = json.loads((args.tokenizer / "config.json").read_text())["vocab_size"]
    for fmt, path in weights.items():
        if export_dtype(args.tokenizer, path) != fmt:
            raise ValueError(f"checkpoint does not match requested {fmt} format")
    report = {"backend": args.backend, "matvec": args.matvec, "prompt_ids": ids[:32],
              "generate": args.generate, "repeat_per_block": args.repeat,
              "warmups_per_block": 1, "formats": {}}
    for fmt, path in weights.items():
        report["formats"][fmt] = {"file_bytes": path.stat().st_size, "blocks": []}
    blocks = list(weights) + list(reversed(weights))
    report["order"] = blocks
    for fmt in blocks:
        sample = invoke(args.engine, args.backend, args.matvec, weights[fmt], ids[:32],
                        ["--generate", str(args.generate), "--benchmark", "--repeat", str(args.repeat)])
        report["formats"][fmt]["blocks"].append(sample)
    for row in report["formats"].values():
        runs = row["blocks"]
        if runs[0]["generated_ids"] != runs[1]["generated_ids"]:
            raise ValueError("non-deterministic token IDs within one weight format")
        itl = median(x for block in runs for x in block["itl_ms"])
        row["median"] = {"ttft_ms": median(x for b in runs for x in b["ttft_ms"]),
                         "itl_ms": itl, "decode_tok_s": 1000 / itl}
    if not args.timings_only:
        report["drift_probe_ids"] = ids
        with tempfile.TemporaryDirectory() as folder:
            def trace(fmt):
                out = Path(folder) / (fmt + ".f32")
                invoke(args.engine, args.backend, args.matvec, weights[fmt], ids,
                       ["--generate", "0", "--logits", str(out)])
                return np.memmap(out, dtype="<f4", mode="r", shape=(len(ids), vocab))
            reference = trace("fp32")
            for fmt in weights:
                if fmt != "fp32":
                    observed = trace(fmt)
                    report["formats"][fmt]["vs_fp32"] = distribution_drift(reference, observed, ids)
                    del observed
            del reference
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
