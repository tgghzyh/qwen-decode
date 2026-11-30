"""Tokenize a prompt, run greedy generation, and decode the completion."""

import argparse
import json
from pathlib import Path
import subprocess

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="exported runtime weights")
    parser.add_argument("--tokenizer", type=Path, required=True, help="HF checkpoint directory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--chat", action="store_true", help="use the Instruct chat template")
    parser.add_argument("--generate", type=int, default=32, help="maximum completion tokens")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--prefill-chunk", type=int, help="maximum prompt tokens processed per layer at once")
    args = parser.parse_args()
    if args.prefill_chunk is not None and args.prefill_chunk < 1:
        parser.error("--prefill-chunk must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if args.chat:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}], tokenize=True, add_generation_prompt=True,
            return_dict=False,
        )
    else:
        ids = tokenizer.encode(args.prompt, add_special_tokens=True)
    if not ids:
        parser.error("prompt must produce at least one token")
    command = [str(args.engine.resolve()), "--model", str(args.model), "--backend", args.backend,
               "--tokens", "-", "--generate", str(args.generate)]
    if args.prefill_chunk is not None:
        command.extend(["--prefill-chunk", str(args.prefill_chunk)])
    result = subprocess.run(command, input=",".join(map(str, ids)) + "\n",
                            stdout=subprocess.PIPE, text=True, check=True)
    generated = json.loads(result.stdout)["generated_ids"]
    stop_ids = tokenizer.eos_token_id
    generation_config = args.tokenizer / "generation_config.json"
    if generation_config.is_file():
        config = json.loads(generation_config.read_text(encoding="utf-8"))
        stop_ids = config.get("eos_token_id", stop_ids)
    stop_ids = set(stop_ids if isinstance(stop_ids, list) else [stop_ids])
    end = next((i for i, token in enumerate(generated) if token in stop_ids), len(generated))
    print(tokenizer.decode(generated[:end], skip_special_tokens=True))


if __name__ == "__main__":
    main()
