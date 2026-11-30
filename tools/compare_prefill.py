"""Compare scalar and chunked prefill logits on a fixed token history and greedy continuation."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def run(engine, model, tokens, backend, generate, chunk=None, dump=None):
    command = [str(engine.resolve()), "--model", str(model), "--backend", backend,
               "--tokens", "-", "--generate", str(generate)]
    if chunk is not None:
        command.extend(["--prefill-chunk", str(chunk)])
    if dump is not None:
        command.extend(["--logits", str(dump)])
    output = subprocess.run(command, input=",".join(map(str, tokens)) + "\n",
                            stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(output.stdout)["generated_ids"]


def compare_rows(reference, candidate, atol, rtol):
    if candidate.shape != reference.shape:
        raise ValueError(f"logit shapes differ: {reference.shape} and {candidate.shape}")
    squared_sum = max_abs = 0.0
    outside_tolerance = 0
    mismatches = []
    first_outliers = []
    min_margin = None
    worst = None
    for position, (baseline, observed) in enumerate(zip(reference, candidate)):
        if not np.isfinite(baseline).all() or not np.isfinite(observed).all():
            raise ValueError(f"non-finite logits at position {position}")
        delta = np.abs(baseline.astype(np.float64) - observed)
        squared_sum += np.dot(delta, delta)
        outside = np.flatnonzero(delta > atol + rtol * np.abs(baseline))
        outside_tolerance += len(outside)
        for token in outside[:8 - len(first_outliers)]:
            first_outliers.append(dict(position=position, token=int(token),
                                       reference=float(baseline[token]), observed=float(observed[token])))
        token = int(delta.argmax())
        if worst is None or delta[token] > max_abs:
            max_abs = float(delta[token])
            worst = dict(position=position, token=token, reference=float(baseline[token]),
                         observed=float(observed[token]))
        top = int(baseline.argmax())
        other = int(observed.argmax())
        runner_up = np.partition(baseline, -2)[-2]
        margin = float(baseline[top] - runner_up)
        if min_margin is None or margin < min_margin["margin"]:
            other_margin = float(observed[other] - np.partition(observed, -2)[-2])
            min_margin = dict(position=position, token=top, margin=margin,
                              observed_token=other, observed_margin=other_margin)
        if top != other:
            mismatches.append(dict(position=position, reference_token=top, observed_token=other,
                                   reference_top1_margin=margin))
    return dict(max_abs_error=max_abs, rms_error=float(np.sqrt(squared_sum / reference.size)),
                worst_logit=worst, outside_tolerance=outside_tolerance, first_outliers=first_outliers,
                top1_agree=len(reference) - len(mismatches), top1_mismatches=mismatches,
                min_reference_top1_margin=min_margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--baseline-engine", type=Path, help="defaults to --engine in scalar mode")
    parser.add_argument("--checkpoint", type=Path, help="also compare both engines to independent CPU HF logits")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--tokens", required=True, help="comma-separated token IDs")
    parser.add_argument("--prefill-chunk", required=True, type=int)
    parser.add_argument("--generate", type=int, default=8)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    tokens = [int(token) for token in args.tokens.split(",")]
    if (args.prefill_chunk < 2 or args.generate < 1 or
            not all(np.isfinite(x) and x >= 0 for x in (args.atol, args.rtol))):
        parser.error("chunk must be >=2, generation positive and tolerances nonnegative")
    with args.model.open("rb") as model:
        magic, vocab = struct.unpack("<8sI", model.read(12))
        if magic not in (b"QDECODE1", b"QDECODE2") or vocab < 2:
            parser.error("invalid packed checkpoint")
    report = dict(model=args.model.name, backend=args.backend, prompt_ids=tokens, positions=len(tokens),
                  vocab=vocab, prefill_chunk=args.prefill_chunk, generate=args.generate,
                  atol=args.atol, rtol=args.rtol)
    with tempfile.TemporaryDirectory() as tmp:
        reference, candidate = (Path(tmp) / name for name in ("scalar.f32", "chunked.f32"))
        for name, path, engine, chunk in (("scalar", reference, args.baseline_engine or args.engine, None),
                                          ("chunked", candidate, args.engine, args.prefill_chunk)):
            run(engine, args.model, tokens, args.backend, 0, chunk, path)
            if path.stat().st_size != len(tokens) * vocab * 4:
                raise ValueError(f"incorrect {name} dump size")
            report[name + "_generated_ids"] = run(engine, args.model, tokens, args.backend,
                                                   args.generate, chunk)
        shape = (len(tokens), vocab)
        ref = np.memmap(reference, mode="r", dtype="<f4", shape=shape)
        obs = np.memmap(candidate, mode="r", dtype="<f4", shape=shape)
        report["logits"] = compare_rows(ref, obs, args.atol, args.rtol)
        if args.checkpoint:
            import torch
            from export import export_dtype
            from verify import reference as hf_reference

            torch.set_num_threads(min(4, torch.get_num_threads()))
            dtype = export_dtype(args.checkpoint, args.model)
            expected, _ = hf_reference(args.checkpoint, tokens, 0, dtype)
            report["hf_dtype"] = dtype
            report["scalar_vs_hf"] = compare_rows(expected, ref, args.atol, args.rtol)
            report["chunked_vs_hf"] = compare_rows(expected, obs, args.atol, args.rtol)
        del ref, obs
    report["greedy_match"] = report["scalar_generated_ids"] == report["chunked_generated_ids"]
    metrics = [report[key] for key in ("logits", "scalar_vs_hf", "chunked_vs_hf") if key in report]
    ok = report["greedy_match"] and all(not m["top1_mismatches"] and not m["outside_tolerance"] for m in metrics)
    report["passed"] = ok
    print(json.dumps(report, indent=2, allow_nan=False))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
