"""Measure batch-one prefill and decode on an idle NVIDIA GPU. Uses only the standard library."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time


# Prefix of the tokenized Qwen2.5 probe in results/formats/qwen7/compare-qwen7-a10.json.
PROBE = [4498, 3015, 93377, 11, 1181, 34615, 1352, 264, 25055, 5944, 13, 576,
         6722, 315, 6323, 374, 26194, 13, 362, 21495, 702, 2326, 11067, 13,
         758, 264, 24551, 11, 279, 1376, 323, 897]


def query(gpu, group, fields):
    command = ["nvidia-smi", "-i", gpu, f"--query-{group}={','.join(fields)}",
               "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, text=True)
    return [dict(zip(fields, row)) for row in csv.reader(output.splitlines(), skipinitialspace=True)]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_case(args, uuid, length, chunk):
    pid_fields = ["pid", "used_gpu_memory"]
    if query(uuid, "compute-apps", pid_fields):
        raise RuntimeError("GPU already has an active compute process")
    ids = (PROBE * ((length + len(PROBE) - 1) // len(PROBE)))[:length]
    command = [str(args.engine.resolve()), "--model", str(args.model.resolve()),
               "--backend", "cuda", "--tokens", ",".join(map(str, ids)), "--generate",
               str(args.generate), "--benchmark", "--repeat", str(args.repeat)]
    if not args.legacy:
        command.extend(["--prefill-chunk", str(chunk)])
    peak, sample_count = 0, 0
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid}
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True) as child:
        try:
            while child.poll() is None:
                for app in query(uuid, "compute-apps", pid_fields):
                    if app["pid"] != str(child.pid):
                        raise RuntimeError("another process started using the GPU")
                    peak = max(peak, int(app["used_gpu_memory"]))
                    sample_count += 1
                time.sleep(0.1)
        finally:
            if child.poll() is None:
                child.terminate()
        stdout, _ = child.communicate()
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
    raw = json.loads(stdout)
    if not sample_count:
        raise RuntimeError("no per-process GPU memory samples obtained")
    if (len(raw["ttft_ms"]) != args.repeat or len(raw["itl_ms"]) != args.repeat
            or len(raw["generated_ids"]) != args.generate):
        raise ValueError("engine returned an unexpected number of timings or tokens")
    ttft = median(raw["ttft_ms"])
    itl = median(raw["itl_ms"])
    return {"input_length": length, "chunk": chunk, "prompt_ids": ids, **raw,
            "sampled_process_peak_mib": peak, "process_memory_samples": sample_count,
            "median_ttft_ms": ttft, "median_itl_ms": itl,
            "prefill_tokens_per_second": 1000 * length / ttft, "decode_tokens_per_second": 1000 / itl}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--gpu", required=True, help="physical nvidia-smi index or UUID")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 128, 512, 1024])
    parser.add_argument("--chunks", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--legacy", action="store_true", help="original binary without --prefill-chunk")
    parser.add_argument("--generate", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if min(args.lengths + args.chunks) < 1 or args.generate < 2 or args.repeat < 1:
        parser.error("lengths, chunks and repeat must be positive and generate must be at least 2")
    chunks = [1] if args.legacy else args.chunks
    gpu, = query(args.gpu, "gpu", ["uuid", "name", "driver_version", "memory.total"])
    uuid = gpu.pop("uuid")
    result = {"gpu": gpu, "engine_sha256": sha256(args.engine), "model": args.model.name,
              "model_sha256": sha256(args.model), "model_bytes": args.model.stat().st_size,
              "legacy_binary": args.legacy, "generate": args.generate, "repeat": args.repeat,
              "warmups_per_process": 1, "memory_sampling_interval_s": 0.1, "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for i, length in enumerate(args.lengths):
        for chunk in (chunks if i % 2 == 0 else chunks[::-1]):
            row = run_case(args, uuid, length, chunk)
            result["cases"].append(row)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            tmp.replace(args.output)
            print(f"{length:4d} tokens  chunk {chunk:2d}  TTFT {row['median_ttft_ms']:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
