"""Build a chat-formatted training corpus from the Taskmaster-1 dataset.

Downloads the Taskmaster-1 dialogue JSON files (if not already present) and
flattens every conversation into turn-delimited plain text:

    <|user|> ...
    <|bot|> ...
    <|user|> ...
    <|bot|> ...
    <|endofdialog|>

The from-scratch GPT is character-level, so these delimiters are just learned
as recurring character patterns. `serve.py` relies on the same delimiters to
format a prompt and to know when the model has finished a reply.

Usage:
    python prepare_data.py            # writes data/chat.txt
"""

import json
import os
import urllib.request

USER_TAG = "<|user|>"
BOT_TAG = "<|bot|>"
END_TAG = "<|endofdialog|>"

SOURCES = {
    "woz-dialogs.json": "https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/TM-1-2019/woz-dialogs.json",
    "self-dialogs.json": "https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/TM-1-2019/self-dialogs.json",
}

RAW_DIR = "data/raw"
OUT_PATH = "data/chat.txt"


def download_sources() -> list[str]:
    os.makedirs(RAW_DIR, exist_ok=True)
    paths = []
    for name, url in SOURCES.items():
        dest = os.path.join(RAW_DIR, name)
        if not os.path.exists(dest):
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(url, dest)
        paths.append(dest)
    return paths


def format_conversation(utterances: list[dict]) -> str | None:
    """Turn one conversation's utterances into delimited text.

    Consecutive utterances from the same speaker are merged into one turn so
    the model sees clean alternating user/bot turns.
    """
    lines: list[str] = []
    cur_speaker = None
    cur_text: list[str] = []

    def flush() -> None:
        if cur_speaker is None or not cur_text:
            return
        tag = USER_TAG if cur_speaker == "USER" else BOT_TAG
        lines.append(f"{tag} {' '.join(cur_text).strip()}")

    for u in utterances:
        speaker = u.get("speaker")
        text = (u.get("text") or "").strip()
        if speaker not in ("USER", "ASSISTANT") or not text:
            continue
        if speaker != cur_speaker:
            flush()
            cur_speaker = speaker
            cur_text = [text]
        else:
            cur_text.append(text)
    flush()

    # Require at least one full exchange.
    if len(lines) < 2:
        return None
    return "\n".join(lines) + f"\n{END_TAG}\n"


def main() -> None:
    paths = download_sources()
    conversations: list[str] = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for conv in data:
            formatted = format_conversation(conv.get("utterances", []))
            if formatted:
                conversations.append(formatted)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    corpus = "\n".join(conversations)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(corpus)

    print(f"conversations: {len(conversations):,}")
    print(f"corpus size: {len(corpus):,} chars")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
