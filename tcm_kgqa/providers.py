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

class AuditedChat:
    def __init__(self, backend, settings):
        self.backend, self.settings = backend, settings
    def complete(self, task, payload):
        import time
        start = time.monotonic()
        try:
            result = self.backend.complete(task, payload)
        except Exception:
            self.record(task, "failed", time.monotonic()-start)
            raise
        self.record(task, "completed", time.monotonic()-start)
        return result
    def record(self, task, status, seconds):
        path = Path(self.settings["call_audit_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"task":task,"status":status,"seconds":round(seconds,3),"backend":self.settings["chat"]["backend"]})+"\n")

def chat_provider(settings):
    from .llm import LocalChat, ServiceChat
    backend = settings.get("chat", {}).get("backend")
    choices = {"local": LocalChat, "service": ServiceChat}
    if backend not in choices:
        raise ValueError("Explicit real chat backend required")
    instance = choices[backend](settings)
    return AuditedChat(instance, settings) if settings.get("call_audit_path") else instance

def embedder_provider(settings):
    from .embedding import LocalDenseEmbedder
    if settings.get("embedding", {}).get("backend") != "local":
        raise ValueError("Explicit real BGE backend required")
    return LocalDenseEmbedder(settings)
