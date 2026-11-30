"""Compare QDECODE2 CPU logits with an independently reconstructed QDECODE1 model."""

import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import cli as legacy


def tensor_layout(tied):
    """Walk the existing FP32 CLI fixture in file order."""
    h, i, v = legacy.HIDDEN, legacy.INTERMEDIATE, legacy.VOCAB
    k = h * legacy.KV_HEADS // legacy.Q_HEADS
    yield "matrix", v, h
    for _ in range(legacy.LAYERS):
        yield "vector", h, 1
        for rows in (h, k, k):
            yield "matrix", rows, h
            yield "bias", rows, 1
        yield "matrix", h, h
        yield "vector", h, 1
        for shape in ((i, h), (i, h), (h, i)):
            yield "matrix", *shape
    yield "vector", h, 1
    if not tied:
        yield "matrix", v, h


def pack_matrix(values, rows, cols, dtype):
    values[:cols] = [0.0] * cols  # An all-zero row uses an INT8 scale of one.
    values[cols:cols + 3] = [-0.375, 0.21875, -(2 ** -24)]
    if dtype == 0:
        payload = struct.pack(f"<{len(values)}f", *values)
        return payload, payload
    if dtype == 1:
        payload = struct.pack(f"<{len(values)}e", *values)
        restored = struct.unpack(f"<{len(values)}e", payload)
    else:
        scales, quantized, restored = [], [], []
        for row in range(rows):
            weights = values[row * cols:(row + 1) * cols]
            scale = max(map(abs, weights)) / 127 or 1.0
            # Round scales to the actual on-disk representation first.
            scale, = struct.unpack("<f", struct.pack("<f", scale))
            signed = [round(x / scale) for x in weights]
            scales.append(scale)
            quantized.extend(signed)
            restored.extend(q * scale for q in signed)
        payload = struct.pack(f"<{rows}f{len(quantized)}b", *scales, *quantized)
    return payload, struct.pack(f"<{len(restored)}f", *restored)


def model_pair(family, tied, dtype):
    original = legacy.checkpoint(tied)
    cursor = legacy.HEADER.size
    reference = bytearray(original[:cursor])
    packed = bytearray(b"QDECODE2") + original[8:cursor] + struct.pack("<II", family, dtype)
    for kind, rows, cols in tensor_layout(tied):
        size = rows * cols * 4
        data = original[cursor:cursor + size]
        cursor += size
        if family == 1 and kind == "bias":
            # The v1 Qwen2 path with explicit zero biases represents Llama.
            reference.extend(bytes(size))
            continue
        restored = data
        if kind == "matrix":
            values = list(struct.unpack(f"<{rows * cols}f", data))
            data, restored = pack_matrix(values, rows, cols, dtype)
        packed.extend(data)
        reference.extend(restored)
    assert cursor == len(original)
    return packed, reference


class PackedTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.weights = Path(folder.name) / "model.qd"
        self.logits = Path(folder.name) / "logits.f32"

    def invoke(self, data, chunk=1):
        self.weights.write_bytes(data)
        return subprocess.run([str(legacy.BINARY), "--model", str(self.weights), "--backend", "cpu",
                               "--tokens", "0,1,7,3", "--generate", "3", "--logits", str(self.logits),
                               "--prefill-chunk", str(chunk)],
                              text=True, capture_output=True, timeout=20)

    def trace(self, data, chunk=1):
        result = self.invoke(data, chunk)
        self.assertEqual(result.returncode, 0, result.stderr)
        blob = self.logits.read_bytes()
        scores = struct.unpack(f"<{6 * legacy.VOCAB}f", blob)
        return json.loads(result.stdout)["generated_ids"], scores

    def test_formats_against_reconstructed_weights(self):
        for family in (0, 1):
            for tied in (False, True):
                for dtype in (0, 1, 2):
                    with self.subTest(family=family, tied=tied, dtype=dtype):
                        packed, reference = model_pair(family, tied, dtype)
                        expected_ids, expected = self.trace(reference)
                        for chunk in (1, 3):
                            ids, scores = self.trace(packed, chunk)
                            self.assertEqual(ids, expected_ids)
                            for value, target in zip(scores, expected):
                                self.assertTrue(math.isclose(value, target, abs_tol=2e-5, rel_tol=2e-5),
                                                (value, target))

    def test_malformed_extended_format(self):
        packed, _ = model_pair(1, True, 2)
        base = legacy.HEADER.size
        for label, data in (
                ("truncated flags", packed[:base + 7]),
                ("unknown family", packed[:base] + struct.pack("<I", 2) + packed[base + 4:]),
                ("unknown dtype", packed[:base + 4] + struct.pack("<I", 3) + packed[base + 8:]),
                ("missing byte", packed[:-1]),
                ("extra byte", packed + bytes(1))):
            with self.subTest(case=label):
                result = self.invoke(data)
                self.assertGreater(result.returncode, 0)
                self.assertIn("qwen-decode:", result.stderr)


if __name__ == "__main__":
    unittest.main()
