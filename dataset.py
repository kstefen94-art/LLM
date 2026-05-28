"""Data loading: turn a text file into batched (input, target) token tensors."""

import torch

from tokenizer import CharTokenizer


class CharDataset:
    """Holds the full corpus as one long tensor of token ids and serves
    random contiguous chunks. Targets are inputs shifted right by one, so the
    model learns to predict the next token at every position.
    """

    def __init__(self, text: str, tokenizer: CharTokenizer, block_size: int, val_split: float):
        self.tokenizer = tokenizer
        self.block_size = block_size

        data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        n_val = int(len(data) * val_split)
        self.train_data = data[:-n_val] if n_val > 0 else data
        self.val_data = data[-n_val:] if n_val > 0 else data

    def get_batch(self, split: str, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.train_data if split == "train" else self.val_data
        # Random start indices; each example is block_size tokens long.
        ix = torch.randint(len(data) - self.block_size, (batch_size,))
        x = torch.stack([data[i:i + self.block_size] for i in ix])
        y = torch.stack([data[i + 1:i + 1 + self.block_size] for i in ix])

        if device == "cuda":
            # Pinned + non-blocking transfer overlaps copy with compute.
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y
