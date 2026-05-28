"""Train the from-scratch GPT on a plain text file.

Usage:
    python train.py                       # uses defaults in config.py
    python train.py --max_iters 5000 --batch_size 64
"""

import argparse
import math
import os
import time

import torch

from config import GPTConfig, TrainConfig
from dataset import CharDataset
from model import GPT
from tokenizer import CharTokenizer


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_lr(it: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / cfg.warmup_iters
    if it >= cfg.max_iters:
        return cfg.min_lr
    progress = (it - cfg.warmup_iters) / (cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def estimate_loss(model: GPT, data: CharDataset, cfg: TrainConfig, device: str) -> dict[str, float]:
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = data.get_batch(split, cfg.batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main() -> None:
    cfg = TrainConfig()
    mcfg = GPTConfig()

    parser = argparse.ArgumentParser(description="Train a small GPT from scratch.")
    parser.add_argument("--data_path", default=cfg.data_path)
    parser.add_argument("--out_dir", default=cfg.out_dir)
    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--max_iters", type=int, default=cfg.max_iters)
    parser.add_argument("--learning_rate", type=float, default=cfg.learning_rate)
    parser.add_argument("--block_size", type=int, default=mcfg.block_size)
    parser.add_argument("--n_layer", type=int, default=mcfg.n_layer)
    parser.add_argument("--n_head", type=int, default=mcfg.n_head)
    parser.add_argument("--n_embd", type=int, default=mcfg.n_embd)
    parser.add_argument("--device", default=cfg.device)
    args = parser.parse_args()

    cfg.data_path = args.data_path
    cfg.out_dir = args.out_dir
    cfg.batch_size = args.batch_size
    cfg.max_iters = args.max_iters
    cfg.learning_rate = args.learning_rate
    mcfg.block_size = args.block_size
    mcfg.n_layer = args.n_layer
    mcfg.n_head = args.n_head
    mcfg.n_embd = args.n_embd

    torch.manual_seed(cfg.seed)
    device = resolve_device(args.device)
    print(f"device: {device}")

    with open(cfg.data_path, encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer.from_text(text)
    mcfg.vocab_size = tokenizer.vocab_size
    data = CharDataset(text, tokenizer, mcfg.block_size, cfg.val_split)
    print(f"corpus: {len(text):,} chars | vocab: {tokenizer.vocab_size} | "
          f"train tokens: {len(data.train_data):,} | val tokens: {len(data.val_data):,}")

    model = GPT(mcfg).to(device)
    print(f"model parameters: {model.num_params() / 1e6:.2f}M")

    optimizer = model.configure_optimizers(cfg.weight_decay, cfg.learning_rate, device)

    os.makedirs(cfg.out_dir, exist_ok=True)
    tokenizer.save(os.path.join(cfg.out_dir, "tokenizer.json"))

    best_val = float("inf")
    t0 = time.time()
    for it in range(cfg.max_iters + 1):
        lr = get_lr(it, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            losses = estimate_loss(model, data, cfg, device)
            dt = time.time() - t0
            print(f"iter {it:>5} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {lr:.2e} | {dt:.1f}s")
            if losses["val"] < best_val:
                best_val = losses["val"]
                ckpt = {
                    "model": model.state_dict(),
                    "model_config": mcfg.__dict__,
                    "iter": it,
                    "best_val": best_val,
                }
                torch.save(ckpt, os.path.join(cfg.out_dir, cfg.ckpt_name))

        if it == cfg.max_iters:
            break

        x, y = data.get_batch("train", cfg.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

    print(f"done. best val loss: {best_val:.4f} | checkpoint: "
          f"{os.path.join(cfg.out_dir, cfg.ckpt_name)}")


if __name__ == "__main__":
    main()
