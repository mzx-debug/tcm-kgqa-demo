from pathlib import Path
from .types import Mention
from .schema import NER_LABELS
from .io import read_json
from .providers import local_directory

class FixtureNER:
    """Literal fictional vocabulary for offline integration checks only."""
    def __init__(self, lexicon):
        self.lexicon = lexicon

    def predict(self, text):
        candidates = []
        for name, label in self.lexicon.items():
            start = text.find(name)
            while start >= 0:
                candidates.append(Mention(name, label, start, start+len(name)))
                start = text.find(name, start+1)
        result = []
        for m in sorted(candidates, key=lambda m: (-len(m.text), m.start, m.label)):
            if not any(m.start < x.end and x.start < m.end for x in result):
                result.append(m)
        return sorted(result, key=lambda m: m.start)

def token_windows(tokenizer, text, max_length=384, stride=64):
    if stride >= max_length-2:
        raise ValueError("stride must be smaller than usable window")
    encoded = tokenizer(text, max_length=max_length, stride=stride, truncation=True,
                        return_overflowing_tokens=True, return_offsets_mapping=True)
    for i, offsets in enumerate(encoded["offset_mapping"]):
        inputs = {k: encoded[k][i] for k in
                  ("input_ids", "attention_mask", "token_type_ids") if k in encoded}
        yield inputs, offsets

def predict_text(model, tokenizer, text, manifest, device):
    import torch
    candidates = {}
    for inputs, offsets in token_windows(tokenizer, text, manifest["max_length"], manifest["stride"]):
        tensors = {k: torch.tensor([v], device=device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**tensors)[0]
        length = logits.shape[-1]
        flat = logits.flatten()
        count = min(int((flat > manifest.get("threshold", 0)).sum().item()),
                    manifest.get("max_spans_per_window", 512))
        if not count:
            continue
        scores, indices = torch.topk(flat, count)
        for score, idx in zip(scores.cpu().tolist(), indices.cpu().tolist()):
            label, rem = divmod(idx, length*length)
            a, b = divmod(rem, length)
            start, end = offsets[a][0], offsets[b][1]
            if offsets[a][1] <= offsets[a][0] or offsets[b][1] <= offsets[b][0]:
                continue
            if start < end:
                key = (manifest["labels"][label], start, end)
                candidates[key] = max(score, candidates.get(key, float("-inf")))
    selected = []
    for (label, start, end), score in sorted(candidates.items(), key=lambda item: -item[1]):
        if not any(start < m.end and m.start < end for m in selected):
            selected.append(Mention(text[start:end], label, start, end))
    return sorted(selected, key=lambda m: m.start)

class LocalNER:
    def __init__(self, settings):
        if not settings.get("allow_model_calls", False):
            raise RuntimeError("Model calls disabled by configuration")
        import torch
        from transformers import AutoTokenizer, AutoModel
        from .ner_model import NerModel
        root = Path(local_directory(settings["ner"]["checkpoint_dir"]))
        self.manifest = read_json(root/"manifest.json")
        if tuple(self.manifest["labels"]) != NER_LABELS:
            raise ValueError("Checkpoint label order differs from project schema")
        self.tokenizer = AutoTokenizer.from_pretrained(root, use_fast=True, local_files_only=True,
                                                        trust_remote_code=False)
        encoder = AutoModel.from_pretrained(root/"encoder", local_files_only=True,
                                             trust_remote_code=False)
        self.device = settings.get("device", "cpu")
        self.model = NerModel(encoder, len(NER_LABELS), self.manifest["head_size"])
        self.model.pointer.load_state_dict(torch.load(root/"pointer_state.pt", map_location="cpu",
                                               weights_only=True))
        self.model.to(self.device).eval()

    def predict(self, text):
        return predict_text(self.model, self.tokenizer, text, self.manifest, self.device)

def ner_provider(settings):
    if settings.get("ner", {}).get("backend", "fixture") == "fixture":
        from .fixtures import LEXICON
        return FixtureNER(LEXICON)
    return LocalNER(settings)
