"""Serve the trained GPT as a chatbot over HTTP.

Loads the checkpoint and tokenizer from `out/`, exposes a JSON chat endpoint,
and serves the web UI in `web/`. The prompt is built with the same turn
delimiters used during training (see prepare_data.py), and generation stops at
the end of the bot's turn (a newline).

Run:
    python serve.py            # http://localhost:8000
    python serve.py --port 5000 --host 0.0.0.0
"""

import argparse
import os

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import GPTConfig
from model import GPT
from tokenizer import CharTokenizer

USER_TAG = "<|user|>"
BOT_TAG = "<|bot|>"
END_TAG = "<|endofdialog|>"

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "web")


class ChatModel:
    """Wraps the GPT with chat-style prompting and a stop condition."""

    def __init__(self, out_dir: str, device: str):
        self.device = device
        self.tokenizer = CharTokenizer.load(os.path.join(out_dir, "tokenizer.json"))
        ckpt = torch.load(os.path.join(out_dir, "ckpt.pt"), map_location=device)
        self.config = GPTConfig(**ckpt["model_config"])
        self.model = GPT(self.config).to(device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        # Characters the model has never seen would crash encode(); drop them.
        self.known = set(self.tokenizer.stoi)

    def _sanitize(self, text: str) -> str:
        return "".join(ch for ch in text if ch in self.known)

    def build_prompt(self, history: list[dict], message: str) -> str:
        """history: list of {"role": "user"|"bot", "text": str}."""
        lines = []
        for turn in history:
            tag = USER_TAG if turn["role"] == "user" else BOT_TAG
            lines.append(f"{tag} {turn['text']}")
        lines.append(f"{USER_TAG} {message}")
        lines.append(f"{BOT_TAG} ")  # model continues from here
        prompt = "\n".join(lines)
        return self._sanitize(prompt)

    @torch.no_grad()
    def reply(self, prompt: str, max_new_tokens: int, temperature: float, top_k: int) -> str:
        ids = self.tokenizer.encode(prompt) or [0]
        idx = torch.tensor(ids, dtype=torch.long, device=self.device)[None, ...]
        out_ids: list[int] = []
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self.model(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            ch = self.tokenizer.itos[next_id.item()]
            if ch == "\n":  # end of the bot's turn
                break
            out_ids.append(next_id.item())
            idx = torch.cat((idx, next_id), dim=1)

        reply = self.tokenizer.decode(out_ids)
        # Strip any delimiter the model may have started emitting.
        for tag in (USER_TAG, BOT_TAG, END_TAG):
            reply = reply.split(tag)[0]
        return reply.strip()


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
    max_new_tokens: int = 200
    temperature: float = 0.8
    top_k: int = 40


def create_app(out_dir: str, device: str) -> FastAPI:
    app = FastAPI(title="From-scratch GPT chatbot")
    chat = ChatModel(out_dir, device)

    @app.post("/api/chat")
    def api_chat(req: ChatRequest):
        # Keep only the most recent turns so the prompt fits the context window.
        history = req.history[-8:]
        prompt = chat.build_prompt(history, req.message)
        reply = chat.reply(prompt, req.max_new_tokens, req.temperature, req.top_k)
        return {"reply": reply or "..."}

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB_DIR, "index.html"))

    if os.path.isdir(WEB_DIR):
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    return app


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the GPT chatbot.")
    parser.add_argument("--out_dir", default="out")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    import uvicorn

    device = resolve_device(args.device)
    print(f"loading model on {device} ...")
    app = create_app(args.out_dir, device)
    print(f"chatbot ready at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
