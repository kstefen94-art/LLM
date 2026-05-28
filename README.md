# LLM — A GPT chatbot from scratch

A small, readable GPT-style (decoder-only) transformer language model, built
from scratch in PyTorch, plus everything needed to train it into a
conversational chatbot and serve it with a web UI.

The architecture follows GPT-2 (pre-norm transformer blocks, learned
positional embeddings, weight-tied output head) and is character-level, kept
deliberately small so every file can be read end to end and trained on a CPU.

> **What to expect:** this is a tiny (~3M parameter) character-level model. After
> a few minutes of CPU training it learns the *shape* of a conversation and
> produces plausible chat-style replies, but it is not a knowledgeable
> assistant like a large commercial model. Scale up the data/model to improve it.

## Project layout

| File             | What it does                                                        |
|------------------|---------------------------------------------------------------------|
| `config.py`      | Model (`GPTConfig`) and training (`TrainConfig`) hyperparameters.    |
| `tokenizer.py`   | Character-level tokenizer (`encode` / `decode`, save / load).        |
| `model.py`       | The GPT: attention, MLP, transformer blocks, generation.            |
| `dataset.py`     | Loads a text file and serves random (input, target) batches.        |
| `prepare_data.py`| Builds the chat training corpus from the Taskmaster-1 dataset.       |
| `train.py`       | Training loop with warmup + cosine LR decay and checkpointing.      |
| `generate.py`    | Raw text sampling from a trained checkpoint (debugging).            |
| `serve.py`       | FastAPI server: chatbot endpoint + serves the web UI.              |
| `web/index.html` | Self-contained chat web UI (no build step).                         |

## Setup

```bash
pip install -r requirements.txt
```

## 1. Prepare the chat data

```bash
python prepare_data.py
```

Downloads the Taskmaster-1 dialogue dataset and flattens every conversation
into turn-delimited text at `data/chat.txt`:

```
<|user|> I want to see a movie tonight
<|bot|> Sure! What movie were you thinking of?
<|endofdialog|>
```

To train on your own data instead, write a file in this same format.

## 2. Train

```bash
python train.py
```

Trains with the defaults in `config.py` and writes the best checkpoint (by
validation loss) plus the tokenizer to `out/`. On a 4-core CPU the default
config (~3M params, 3000 iters) trains in roughly 20 minutes; it auto-detects
CUDA if a GPU is available. Common overrides:

```bash
python train.py --max_iters 6000 --n_layer 6 --n_embd 384
```

## 3. Chat (web UI)

```bash
python serve.py                 # http://localhost:8000
python serve.py --host 0.0.0.0 --port 8000   # expose on your LAN
```

Open the URL in a browser and chat. The server formats your message with the
same turn delimiters used in training, generates the bot's turn, and stops at
the end of the reply.

To embed this in an existing site, point your frontend at the JSON endpoint:

```
POST /api/chat
{ "message": "hello", "history": [{"role":"user","text":"..."},{"role":"bot","text":"..."}] }
-> { "reply": "..." }
```

## How it works

1. **Tokenize** — each distinct character becomes an integer token.
2. **Embed** — tokens and their positions are mapped to vectors and summed.
3. **Transformer blocks** — causal multi-head self-attention (each position
   attends only to earlier positions) followed by a position-wise MLP, both in
   pre-norm residual connections.
4. **Predict** — a final linear head produces a distribution over the next
   token; training minimizes cross-entropy against the true next token.
5. **Chat** — at inference the conversation is rendered with `<|user|>` /
   `<|bot|>` delimiters; the model continues the bot's turn until a newline.

## Ways to improve it

- Train longer (`--max_iters`) and bigger (`--n_layer`, `--n_embd`).
- Add more / better conversational data in the same delimited format.
- Swap the character tokenizer for a BPE tokenizer.
- Add gradient accumulation and mixed precision for larger effective batches.
