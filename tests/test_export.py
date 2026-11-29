"""Byte-level checks for compact weight storage. Run with the Python requirements installed."""

import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from safetensors import safe_open
from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export import model_layout, write_tensor


class ExportTest(unittest.TestCase):
    def test_int8_rows_and_fp32_vectors(self):
        weights = torch.tensor([[127.0, 0.5, 1.5, -2.5], [0.0] * 4, [-254.0, 3.0, 5.0, -7.0]])
        norm = torch.tensor([1.125, 0.25])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.safetensors"
            save_file({"w": weights, "n": norm}, str(path))
            output = io.BytesIO()
            with safe_open(path, framework="pt") as handle:
                for key in ("w", "n"):
                    data = handle.get_slice(key)
                    write_tensor(output, key, data, tuple(data.get_shape()), "int8")
        expected = struct.pack("<3f12b2f", 1.0, 1.0, 2.0, 127, 0, 2, -2,
                               0, 0, 0, 0, -127, 2, 2, -4, 1.125, 0.25)
        self.assertEqual(output.getvalue(), expected)

    def test_format_and_bias_layout(self):
        config = dict(model_type="qwen2", vocab_size=9, hidden_size=8, intermediate_size=17,
                      num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=32, rms_norm_eps=1e-5)
        header, layout = model_layout(config)
        self.assertEqual(header[:8], b"QDECODE1")
        self.assertEqual(len(header), 48)
        self.assertEqual(sum(name.endswith(".bias") for name, _ in layout), 3)
        config["model_type"] = "llama"
        for code, dtype in enumerate(("fp32", "fp16", "int8")):
            with self.subTest(dtype=dtype):
                header, layout = model_layout(config, dtype)
                self.assertEqual(header[:8], b"QDECODE2")
                self.assertEqual(struct.unpack("<II", header[48:]), (1, code))
                self.assertFalse(any(name.endswith(".bias") for name, _ in layout))
        for option in ({"attention_bias": True}, {"mlp_bias": True}, {"sliding_window": 12},
                       {"rope_scaling": {"type": "linear", "factor": 2}},
                       {"partial_rotary_factor": 0.5}):
            with self.subTest(option=option), self.assertRaises(ValueError):
                model_layout(config | option)


if __name__ == "__main__":
    unittest.main()
