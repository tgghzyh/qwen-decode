"""Pack a dense Qwen2 or Llama checkpoint for the C++ decoder."""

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


FAMILIES = {"qwen2": 0, "llama": 1}
DTYPES = {"fp32": 0, "fp16": 1, "int8": 2}


def model_layout(config, dtype="fp32"):
    family = config.get("model_type")
    if family not in FAMILIES or config.get("hidden_act", "silu") != "silu":
        raise ValueError("expected a dense Qwen2 or Llama model with a SiLU MLP")
    if dtype not in DTYPES:
        raise ValueError(f"unsupported matrix dtype: {dtype}")
    architecture = "Qwen2ForCausalLM" if family == "qwen2" else "LlamaForCausalLM"
    if config.get("architectures") and config["architectures"] != [architecture]:
        raise ValueError(f"expected the {architecture} architecture")
    if config.get("mlp_bias") or (family == "llama" and config.get("attention_bias")):
        raise ValueError("this model's projection biases are unsupported")
    if (config.get("use_sliding_window") or config.get("quantization_config")
            or (family == "llama" and config.get("sliding_window"))
            or any(t != "full_attention" for t in config.get("layer_types") or [])):
        raise ValueError("expected dense, full attention")
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    if (set(rope) - {"rope_type", "type", "rope_theta", "partial_rotary_factor"}
            or rope.get("rope_type", rope.get("type", "default")) != "default"
            or rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 1)) != 1):
        raise ValueError("expected unscaled RoPE over the full head")
    keys = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "max_position_embeddings")
    dims = [config.get("num_key_value_heads", config["num_attention_heads"])
            if key == "num_key_value_heads" else config[key] for key in keys]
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
    if family == "qwen2" and dtype == "fp32":
        header = struct.pack("<8s7I2fI", b"QDECODE1", *dims, eps, theta, tied)
    else:
        header = struct.pack("<8s7I2f3I", b"QDECODE2", *dims, eps, theta, tied,
                             FAMILIES[family], DTYPES[dtype])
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
        tensors.extend((f"model.layers.{layer}.{name}", shape) for name, shape in parts
                       if family == "qwen2" or not name.endswith(".bias"))
    tensors.append(("model.norm.weight", (hidden,)))
    if not tied:
        tensors.append(("lm_head.weight", (vocab, hidden)))
    return header, tensors


def export_dtype(checkpoint, packed):
    """Read storage type and verify the packed layout header against the supplied config."""
    with packed.open("rb") as file:
        header = file.read(56)
    if header.startswith(b"QDECODE1"):
        dtype = "fp32"
        header = header[:48]
    elif header.startswith(b"QDECODE2") and len(header) == 56:
        code = struct.unpack_from("<I", header, 52)[0]
        dtype = next((name for name, value in DTYPES.items() if value == code), None)
        if dtype is None:
            raise ValueError(f"unrecognized packed matrix dtype {code}")
    else:
        raise ValueError("unknown packed file header")
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    expected_header, _ = model_layout(config, dtype)
    # Writers may serialize Qwen2 FP32 in either version.
    if expected_header.startswith(b"QDECODE1") and header.startswith(b"QDECODE2"):
        expected_header = b"QDECODE2" + expected_header[8:] + struct.pack("<II", 0, 0)
    if header != expected_header:
        raise ValueError("packed header does not match the HF checkpoint configuration")
    return dtype


def write_tensor(out, name, data, shape, dtype):
    if tuple(data.get_shape()) != shape:
        raise ValueError(f"{name}: expected {shape}, got {data.get_shape()}")
    if data.get_dtype() not in {"F64", "F32", "F16", "BF16"}:
        raise ValueError(f"{name}: expected floating-point weights")
    # Vectors stay FP32. Only 2-D matrices receive compact storage.
    storage = dtype if len(shape) == 2 else "fp32"
    scales_offset = out.tell()
    if storage == "int8":
        out.seek(4 * shape[0], os.SEEK_CUR)
    rows = max(1, (16 << 20) // (4 * math.prod(shape[1:])))
    for start in range(0, shape[0], rows):
        chunk = data[start:start + rows].to(torch.float32)
        if storage == "int8":
            peak = chunk.abs().amax(dim=1)
            scales = torch.where(peak == 0, 1.0, peak / 127.0)
            if not torch.all(torch.isfinite(scales) & (scales > 0)):
                raise ValueError(f"{name}: cannot represent row scale in FP32")
            codes = (chunk / scales[:, None]).round().clamp_(-127, 127).to(torch.int8)
            values_offset = out.tell()
            out.seek(scales_offset + 4 * start)
            out.write(scales.numpy().astype("<f4", copy=False).tobytes())
            out.seek(values_offset)
            out.write(codes.numpy().tobytes())
        else:
            if storage == "fp16":
                chunk = chunk.to(torch.float16)
                if not torch.isfinite(chunk).all():
                    raise ValueError(f"{name}: non-finite FP16 weight")
            out.write(chunk.numpy().astype("<f2" if storage == "fp16" else "<f4",
                                          copy=False).tobytes())


def export_checkpoint(source, destination, dtype="fp32"):
    source, destination = Path(source), Path(destination)
    if destination.is_symlink():
        raise ValueError("output path is a symbolic link")
    if destination.exists():
        with destination.open("rb") as existing:
            if existing.read(8) not in (b"QDECODE1", b"QDECODE2"):
                raise ValueError(f"refusing to replace a file that is not a decoder export: {destination}")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    header, tensors = model_layout(config, dtype)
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
            expected = {name for name, _ in tensors}
            unexpected_bias = [key for key in files if key.endswith(".bias") and key not in expected]
            if unexpected_bias:
                raise ValueError(f"unsupported projection bias: {unexpected_bias[0]}")
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
                temporary = Path(out.name)
                out.write(header)
                for name, shape in tensors:
                    if name not in files:
                        raise ValueError(f"missing tensor {name}")
                    data = files[name].get_slice(name)
                    write_tensor(out, name, data, shape, dtype)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local Hugging Face checkpoint directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--dtype", choices=DTYPES, default="fp32", help="matrix weight storage")
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output, args.dtype)
    print(f"Packed {args.output.stat().st_size:,} bytes into {args.output}")
