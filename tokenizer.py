"""Character-level tokenizer.

Kept deliberately simple: every distinct character in the training corpus
becomes one token. This is enough to train and sample a working GPT without
pulling in a BPE dependency, and makes the encode/decode round-trip trivial
to reason about.
"""

import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, stoi: dict[str, int], itos: dict[int, str]):
        self.stoi = stoi
        self.itos = itos

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for ch, i in stoi.items()}
        return cls(stoi, itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # JSON keys are strings; store itos with string keys and rebuild on load.
        payload = {"stoi": self.stoi, "itos": {str(k): v for k, v in self.itos.items()}}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        stoi = payload["stoi"]
        itos = {int(k): v for k, v in payload["itos"].items()}
        return cls(stoi, itos)
