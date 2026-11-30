"""Compare every vocabulary logit from cached C++ inference with no-cache HF inference."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config

from export import DTYPES, export_checkpoint, export_dtype


def tiny_checkpoint(directory, tied, family="qwen2"):
    config_class = Qwen2Config if family == "qwen2" else LlamaConfig
    config = config_class(
        vocab_size=97, hidden_size=48, intermediate_size=91, num_hidden_layers=2,
        num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=64,
        rope_theta=1_000_000.0, tie_word_embeddings=tied, initializer_range=0.08,
    )
    torch.manual_seed(268)
    model = AutoModelForCausalLM.from_config(config)
    # Random nonzero biases exercise the Q, K and V bias vectors.
    with torch.no_grad():
        for layer in model.model.layers:
            for projection in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                if projection.bias is not None:
                    projection.bias.uniform_(-0.2, 0.2)
    model.save_pretrained(directory, safe_serialization=True, max_shard_size="128KB")


def match_matrix_storage(model, dtype):
    if dtype == "fp32":
        return
    # parameters() visits a tied embedding/output matrix once. Model loading above
    # expands source BF16/FP16 to FP32 before either storage transformation.
    for weight in model.parameters():
        if weight.ndim != 2:
            continue
        for chunk in weight.split(max(1, (4 << 20) // weight.shape[1])):
            if dtype == "fp16":
                chunk.copy_(chunk.half().float())
            else:
                # Independent NumPy reference. Never read the runtime's packed codes/scales.
                matrix = chunk.numpy()
                scale = np.abs(matrix).max(axis=1, keepdims=True) / np.float32(127)
                scale[scale == 0] = 1
                rounded = np.clip(np.rint(matrix / scale), -127, 127)
                chunk.copy_(torch.from_numpy(rounded * scale))


@torch.inference_mode()
def reference(checkpoint, prompt, count, dtype="fp32"):
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    match_matrix_storage(model, dtype)
    history = prompt.copy()
    # Each invocation starts with an empty cache and sees the entire history.
    result = model(torch.tensor([history]), use_cache=False).logits[0]
    rows = [result.numpy()]
    generated = []
    for step in range(count):
        token = int(result[-1].argmax())
        generated.append(token)
        history.append(token)
        if step + 1 < count:
            result = model(torch.tensor([history]), use_cache=False).logits[0]
            rows.append(result[-1:].numpy())
    return np.concatenate(rows), generated


def check(checkpoint, packed, args, prompt, temp, case):
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    expected, greedy = reference(checkpoint, prompt, args.generate, args.dtype)
    if not np.isfinite(expected).all():
        raise ValueError("reference logits contain non-finite values")
    for mode in ("fused", "unfused"):
        output_path = temp / f"{mode}.bin"
        command = [str(args.engine.resolve()), "--model", str(packed), "--backend", args.backend,
                   "--matvec", args.matvec, "--tokens", "-", "--generate", str(args.generate),
                   "--prefill-chunk", str(args.prefill_chunk)]
        input_ids = ",".join(map(str, prompt)) + "\n"
        if mode == "unfused":
            command.append("--unfused")
        output = subprocess.run([*command, "--logits", str(output_path)],
                                input=input_ids, check=True, text=True, stdout=subprocess.PIPE)
        ids = json.loads(output.stdout)["generated_ids"]
        # Without a logits dump the engine only projects the final prompt position.
        fast_output = subprocess.run(command, input=input_ids, check=True, text=True, stdout=subprocess.PIPE)
        fast_ids = json.loads(fast_output.stdout)["generated_ids"]
        observed = np.fromfile(output_path, dtype="<f4").reshape(expected.shape)
        error = np.abs(observed - expected)
        row, token = np.unravel_index(error.argmax(), expected.shape)
        print(json.dumps({"case": case, "family": config["model_type"], "dtype": args.dtype,
                          "backend": args.backend, "mode": mode, "matvec": args.matvec,
                          "prefill_chunk": args.prefill_chunk,
                          "positions": len(expected), "vocab": expected.shape[1],
                          "max_abs_error": float(error[row, token]), "worst_position": int(row),
                          "worst_token_id": int(token), "atol": args.atol, "rtol": args.rtol,
                          "greedy_match": ids == greedy, "fast_prompt_greedy_match": fast_ids == greedy}))
        np.testing.assert_allclose(observed, expected, rtol=args.rtol, atol=args.atol, equal_nan=False)
        if ids != greedy:
            raise ValueError(f"greedy mismatch: engine {ids}, reference {greedy}")
        if fast_ids != greedy:
            raise ValueError(f"fast prompt mismatch: engine {fast_ids}, reference {greedy}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--matvec", choices=("auto", "native"), default="auto",
                        help="matrix-vector implementation passed to the engine")
    parser.add_argument("--checkpoint", type=Path, help="HF directory; defaults to Qwen2/Llama fixtures")
    parser.add_argument("--model", type=Path, help="existing export of --checkpoint")
    parser.add_argument("--dtype", choices=DTYPES, help="defaults to the existing export's dtype or fp32")
    parser.add_argument("--tokens", default="11,2,29,4,7,3,54,15")
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--prefill-chunk", type=int, default=1)
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.model and not args.checkpoint:
        parser.error("--model requires --checkpoint")
    if args.model:
        storage = export_dtype(args.checkpoint, args.model)
        if args.dtype and args.dtype != storage:
            parser.error(f"--model stores {storage} matrices, received --dtype {args.dtype}")
        args.dtype = storage
    else:
        args.dtype = args.dtype or "fp32"
    if args.generate < 0:
        parser.error("--generate must be nonnegative")
    if args.prefill_chunk < 1:
        parser.error("--prefill-chunk must be positive")
    if args.atol is None:
        args.atol = 1e-3 if args.checkpoint else 2e-5
    prompt = [int(token) for token in args.tokens.split(",")]
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory(prefix="qwen-verify-") as folder:
        temp = Path(folder)
        if args.checkpoint:
            packed = args.model or temp / "weights.qd"
            if not args.model:
                export_checkpoint(args.checkpoint, packed, args.dtype)
            check(args.checkpoint, packed, args, prompt, temp, "checkpoint")
        else:
            for family in ("qwen2", "llama"):
                for tied in (True, False):
                    case = f"tiny-{family}-{'tied' if tied else 'untied'}"
                    checkpoint = temp / case
                    tiny_checkpoint(checkpoint, tied=tied, family=family)
                    packed = temp / f"{case}.qd"
                    export_checkpoint(checkpoint, packed, args.dtype)
                    check(checkpoint, packed, args, prompt, temp, case)


if __name__ == "__main__":
    main()
