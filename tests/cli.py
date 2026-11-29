"""Offline CLI regression tests, using a tiny deterministic Qwen2 fixture."""

import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


BINARY = Path(sys.argv.pop(1)).resolve()
HEADER = struct.Struct("<8s7I2fI")
VOCAB, HIDDEN, INTERMEDIATE, LAYERS, Q_HEADS, KV_HEADS, LIMIT = 19, 8, 13, 2, 2, 1, 24


def checkpoint(tied):
    rng = random.Random(73)
    blob = bytearray(HEADER.pack(b"QDECODE1", VOCAB, HIDDEN, INTERMEDIATE, LAYERS,
                                 Q_HEADS, KV_HEADS, LIMIT, 1e-6, 1000000.0, tied))

    def tensor(count, offset=0.0):
        values = [offset + rng.uniform(-0.25, 0.25) for _ in range(count)]
        blob.extend(struct.pack(f"<{count}f", *values))

    kv = HIDDEN * KV_HEADS // Q_HEADS
    tensor(VOCAB * HIDDEN)
    for _ in range(LAYERS):
        tensor(HIDDEN, 1.0)
        for projected in (HIDDEN, kv, kv):
            tensor(HIDDEN * projected)
            tensor(projected)
        tensor(HIDDEN * HIDDEN)
        tensor(HIDDEN, 1.0)
        for _ in range(3):
            tensor(INTERMEDIATE * HIDDEN)
    tensor(HIDDEN, 1.0)
    if not tied:
        tensor(VOCAB * HIDDEN)
    return blob


class CliTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.model = self.directory / "model.qd"
        self.model.write_bytes(checkpoint(tied=False))

    def invoke(self, tokens, *args, fails=False):
        result = subprocess.run(
            [str(BINARY), "--model", str(self.model), "--tokens", ",".join(map(str, tokens)),
             *map(str, args)],
            capture_output=True, text=True, timeout=20, check=False,
        )
        if fails:
            self.assertGreater(result.returncode, 0, result.stdout)
            self.assertIn("qwen-decode:", result.stderr)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def trace(self, tokens, *args, generate=0):
        path = self.directory / "logits.bin"
        output = self.invoke(tokens, "--generate", generate, "--logits", path, *args)
        blob = path.read_bytes()
        rows = list(struct.iter_unpack(f"<{VOCAB}f", blob))
        self.assertEqual(len(rows), len(tokens) + max(0, generate - 1))
        self.assertTrue(all(math.isfinite(value) for row in rows for value in row))
        return output["generated_ids"], rows

    def assert_logits_close(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertTrue(math.isclose(x, y, abs_tol=2e-5, rel_tol=2e-5), (x, y))

    def test_weight_tying_and_fusion(self):
        prompt = [1, 10, 5, 3]
        for tied in (False, True):
            with self.subTest(tied=tied):
                self.model.write_bytes(checkpoint(tied))
                ids, fused = self.trace(prompt, generate=4)
                baseline_ids, separate = self.trace(prompt, "--unfused", generate=4)
                self.assertEqual(len(ids), 4)
                self.assertEqual(ids, baseline_ids)
                for a, b in zip(fused, separate):
                    self.assert_logits_close(a, b)

    def test_cached_generation_matches_prefix_replay(self):
        prompt = [1, 10, 5]
        ids, incremental = self.trace(prompt, generate=4)
        sequence = prompt + ids
        for index, logits in enumerate(incremental):
            with self.subTest(length=index + 1):
                empty, replay = self.trace(sequence[:index + 1])
                self.assertEqual(empty, [])  # --generate 0 still processes the prompt.
                self.assert_logits_close(logits, replay[-1])
                if index >= len(prompt) - 1:
                    self.assertEqual(sequence[index + 1], max(range(VOCAB), key=logits.__getitem__))
        _, changed = self.trace([2, 10, 5])
        self.assertGreater(max(abs(x - y) for x, y in zip(changed[-1], incremental[2])), 1e-5)

    def test_cache_reset_between_benchmark_runs(self):
        prompt = [7, 9]
        args = ("--generate", 3, "--context", 4)
        expected = self.invoke(prompt, *args)["generated_ids"]
        bench = self.invoke(prompt, *args, "--benchmark", "--repeat", 2)
        self.assertEqual(bench["generated_ids"], expected)
        for metric in ("ttft_ms", "itl_ms"):
            self.assertEqual(len(bench[metric]), 2)
            self.assertTrue(all(math.isfinite(v) and v >= 0 for v in bench[metric]))

    def test_invalid_arguments(self):
        for tokens, args in (([VOCAB], ()), ([-1], ()), ([1, 2], ("--context", 1)),
                             ([0], ("--context", LIMIT + 1)), ([0], ("--context", 0)),
                             ([0], ("--benchmark", "--generate", 1))):
            with self.subTest(tokens=tokens, args=args):
                self.invoke(tokens, *args, fails=True)

    def test_prompt_projection_elision(self):
        for prompt in ([4], [6, 12, 4, 8, 2]):
            for flags in ([], ["--unfused"]):
                with self.subTest(prompt=prompt, flags=flags):
                    reference, _ = self.trace(prompt, *flags, generate=6)
                    for policy in ([], ["--project-all"]):
                        ids = self.invoke(prompt, "--generate", 6, *flags, *policy)["generated_ids"]
                        self.assertEqual(ids, reference)

    def test_corrupt_files(self):
        valid = checkpoint(tied=False)
        for bad in (b"", valid[:HEADER.size - 1], b"BADMAGIC" + valid[8:],
                    valid[:-4], valid + bytes(1)):
            with self.subTest(size=len(bad)):
                self.model.write_bytes(bad)
                self.invoke([0], fails=True)

        for field, value in ((1, 0), (2, 7), (5, 3), (6, 0), (7, 0),
                             (8, float("nan")), (9, -1.0), (10, 3)):
            with self.subTest(field=field, value=value):
                fields = list(HEADER.unpack_from(valid))
                fields[field] = value
                self.model.write_bytes(HEADER.pack(*fields) + valid[HEADER.size:])
                self.invoke([0], fails=True)

    def test_preserves_weights_when_dump_aliases_input(self):
        original = self.model.read_bytes()
        self.invoke([1], "--logits", self.model, fails=True)
        self.assertEqual(original, self.model.read_bytes())


if __name__ == "__main__":
    unittest.main()
