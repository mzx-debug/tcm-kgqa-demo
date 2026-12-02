"""Provider factories: importing this module never loads a model."""
import json
import os
import re
from pathlib import Path

def parse_json_response(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if text.startswith("~~~"):
        text = re.sub(r"^~~~(?:json)?\s*|\s*~~~$", "", text).strip()
    # Also accept conventional fenced JSON without evaluating any source code.
    fence = chr(96) * 3
    if text.startswith(fence):
        text = text[len(fence):].strip()
        if text.startswith("json"):
            text = text[4:].lstrip()
        if text.endswith(fence):
            text = text[:-len(fence)].rstrip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value

def local_directory(path):
    p = Path(os.path.expandvars(str(path))).expanduser()
    if not p.is_dir():
        raise ValueError(f"Local model directory required: {p}. No download attempted.")
    return str(p.resolve())

def chat_provider(settings):
    from .llm import MockChat, LocalChat, ServiceChat
    backend = settings.get("chat", {}).get("backend", "mock")
    choices = {"mock": MockChat, "local": LocalChat, "service": ServiceChat}
    if backend not in choices:
        raise ValueError(f"Unknown chat backend: {backend}")
    return MockChat() if backend == "mock" else choices[backend](settings)

def embedder_provider(settings):
    from .embedding import HashEmbedder, LocalDenseEmbedder
    backend = settings.get("embedding", {}).get("backend", "hash")
    if backend == "hash":
        return HashEmbedder(settings.get("embedding", {}).get("dimension", 64))
    if backend == "local":
        return LocalDenseEmbedder(settings)
    raise ValueError(f"Unknown embedding backend: {backend}")
