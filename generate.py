"""Sample text from a trained GPT checkpoint.

Usage:
    python generate.py --prompt "ROMEO:" --max_new_tokens 500
"""

import argparse
import os

import torch

from config import GPTConfig
from model import GPT
from tokenizer import CharTokenizer


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained GPT.")
    parser.add_argument("--out_dir", default="out")
    parser.add_argument("--ckpt_name", default="ckpt.pt")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max_new_tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    tokenizer = CharTokenizer.load(os.path.join(args.out_dir, "tokenizer.json"))
    ckpt = torch.load(os.path.join(args.out_dir, args.ckpt_name), map_location=device)

    mcfg = GPTConfig(**ckpt["model_config"])
    model = GPT(mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    start_ids = tokenizer.encode(args.prompt)
    idx = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
