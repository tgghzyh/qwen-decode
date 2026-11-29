"""Pack a local Qwen2 checkpoint into the little-endian QDECODE1 runtime format."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import struct
import tempfile

from safetensors import safe_open
import torch


def model_layout(config):
    if config.get("model_type") != "qwen2" or config.get("hidden_act", "silu") != "silu":
        raise ValueError("expected a Qwen2 model with a SiLU MLP")
    if (config.get("use_sliding_window") or config.get("quantization_config")
            or any(t != "full_attention" for t in config.get("layer_types") or [])):
        raise ValueError("expected dense, full attention")
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    if (set(rope) - {"rope_type", "type", "rope_theta", "partial_rotary_factor"}
            or rope.get("rope_type", rope.get("type", "default")) != "default"
            or rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 1)) != 1):
        raise ValueError("expected unscaled RoPE over the full head")
    keys = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "max_position_embeddings")
    dims = [config[key] for key in keys]
    if any(type(x) is not int or not 0 < x < 2**31 for x in dims):
        raise ValueError("model dimensions must be positive int32 values")
    vocab, hidden, ffn, layers, heads, kv_heads, _ = dims
    head_dim = hidden // heads
    if (hidden % heads or heads % kv_heads or head_dim % 2
            or config.get("head_dim", head_dim) != head_dim):
        raise ValueError("unsupported head dimensions")
    eps = config["rms_norm_eps"]
    theta = rope.get("rope_theta", config.get("rope_theta", 10_000.0))
    if not all(math.isfinite(x) and x > 0 for x in (eps, theta)):
        raise ValueError("epsilon and RoPE theta must be positive and finite")
    tied = config.get("tie_word_embeddings", False)
    if not isinstance(tied, bool):
        raise ValueError("tie_word_embeddings must be boolean")
    header = struct.pack("<8s7I2fI", b"QDECODE1", *dims, eps, theta, tied)
    kv_dim = head_dim * kv_heads
    tensors = [("model.embed_tokens.weight", (vocab, hidden))]
    for layer in range(layers):
        parts = [
            ("input_layernorm.weight", (hidden,)),
            ("self_attn.q_proj.weight", (hidden, hidden)),
            ("self_attn.q_proj.bias", (hidden,)),
            ("self_attn.k_proj.weight", (kv_dim, hidden)),
            ("self_attn.k_proj.bias", (kv_dim,)),
            ("self_attn.v_proj.weight", (kv_dim, hidden)),
            ("self_attn.v_proj.bias", (kv_dim,)),
            ("self_attn.o_proj.weight", (hidden, hidden)),
            ("post_attention_layernorm.weight", (hidden,)),
            ("mlp.gate_proj.weight", (ffn, hidden)),
            ("mlp.up_proj.weight", (ffn, hidden)),
            ("mlp.down_proj.weight", (hidden, ffn)),
        ]
        tensors.extend((f"model.layers.{layer}.{name}", shape) for name, shape in parts)
    tensors.append(("model.norm.weight", (hidden,)))
    if not tied:
        tensors.append(("lm_head.weight", (vocab, hidden)))
    return header, tensors


def export_checkpoint(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.is_symlink():
        raise ValueError("output path is a symbolic link")
    if destination.exists():
        with destination.open("rb") as existing:
            if existing.read(8) != b"QDECODE1":
                raise ValueError(f"refusing to replace a file that is not a QDECODE1 export: {destination}")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    header, tensors = model_layout(config)
    index = source / "model.safetensors.index.json"
    if index.exists():
        manifests = json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
        shards = [source / name for name in sorted(set(manifests))]
    else:
        shards = [source / "model.safetensors"]
    if destination.resolve() in {p.resolve() for p in [source / "config.json", index, *shards]}:
        raise ValueError("output path overlaps the input checkpoint")
    temporary = None
    try:
        with ExitStack() as stack:
            files = {}
            for path in shards:
                handle = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                for key in handle.keys():
                    if key in files:
                        raise ValueError(f"duplicate tensor {key}")
                    files[key] = handle
            # HF may save either alias of a tied embedding.
            if ("model.embed_tokens.weight" not in files and config.get("tie_word_embeddings")
                    and "lm_head.weight" in files):
                tensors[0] = ("lm_head.weight", tensors[0][1])
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
                temporary = Path(out.name)
                out.write(header)
                for name, shape in tensors:
                    if name not in files:
                        raise ValueError(f"missing tensor {name}")
                    data = files[name].get_slice(name)
                    if tuple(data.get_shape()) != shape:
                        raise ValueError(f"{name}: expected {shape}, got {data.get_shape()}")
                    # Convert up to 16 MiB of output at a time, including the vocabulary matrix.
                    rows = max(1, (16 << 20) // (4 * math.prod(shape[1:])))
                    for start in range(0, shape[0], rows):
                        chunk = data[start:start + rows]
                        if not chunk.is_floating_point():
                            raise ValueError(f"{name}: expected floating-point weights")
                        array = chunk.to(torch.float32).numpy().astype("<f4", copy=False)
                        out.write(array.tobytes(order="C"))
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local Hugging Face checkpoint directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output)
    print(f"Packed {args.output.stat().st_size:,} bytes into {args.output}")
