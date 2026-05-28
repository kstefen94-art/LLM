"""Model and training configuration for the from-scratch GPT."""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Hyperparameters that define the transformer's shape."""

    vocab_size: int = 256          # set at runtime from the tokenizer
    block_size: int = 128          # max context length (tokens)
    n_layer: int = 4               # number of transformer blocks
    n_head: int = 4                # attention heads per block
    n_embd: int = 256              # embedding / residual stream width
    dropout: float = 0.1
    bias: bool = True              # use bias in Linear / LayerNorm


@dataclass
class TrainConfig:
    """Everything the training loop needs."""

    data_path: str = "data/chat.txt"
    out_dir: str = "out"
    ckpt_name: str = "ckpt.pt"

    batch_size: int = 32
    max_iters: int = 3000
    eval_interval: int = 250
    eval_iters: int = 50           # batches averaged per evaluation
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_iters: int = 100
    min_lr: float = 3e-5

    # fraction of data held out for validation
    val_split: float = 0.1
    seed: int = 1337
    device: str = "auto"           # "auto" -> cuda if available else cpu
