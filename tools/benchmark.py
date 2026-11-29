"""Measure warmed, batch-one generation while changing a single runtime option."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--compare", choices=["fusion", "projection"], default="fusion")
    parser.add_argument("--tokens", default=",".join(["11,2,29,4,7,3,54,15"] * 4))
    parser.add_argument("--generate", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=3,
                        help="measured sequences per block, following one full warmup")
    args = parser.parse_args()
    blocks = []
    generated = None
    fast, baseline = ("fused", "unfused") if args.compare == "fusion" else ("last", "all")
    baseline_flag = "--unfused" if args.compare == "fusion" else "--project-all"
    for mode in [fast, baseline, baseline, fast]:
        cmd = [str(args.engine.resolve()), "--model", str(args.model), "--backend", args.backend,
               "--tokens", args.tokens, "--generate", str(args.generate), "--benchmark",
               "--repeat", str(args.repeat)]
        if mode == baseline:
            cmd.append(baseline_flag)
        data = json.loads(subprocess.check_output(cmd, text=True))
        ids = data.pop("generated_ids")
        if generated is not None and generated != ids:
            raise ValueError("greedy token IDs differ across benchmark blocks")
        generated = ids
        blocks.append({"mode": mode, **data})
    summary = {}
    for mode in (fast, baseline):
        ttft, itl = (median(x for b in blocks if b["mode"] == mode for x in b[key])
                     for key in ("ttft_ms", "itl_ms"))
        summary[mode] = {"ttft_ms": ttft, "itl_ms": itl, "decode_tok_s": 1000 / itl}
    print(json.dumps({"backend": args.backend, "compare": args.compare,
                      "prompt_ids": list(map(int, args.tokens.split(","))),
                      "generated_ids": generated, "warmups_per_block": 1, "blocks": blocks,
                      "median": summary}, indent=2))


if __name__ == "__main__":
    main()
