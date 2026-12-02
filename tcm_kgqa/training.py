"""Explicit local training only. All pretrained files must already exist."""
from pathlib import Path
import random
from .data import bio_records
from .schema import NER_LABELS
from .providers import local_directory
from .io import write_json

def train_ner(config, train_path, dev_path, output_dir):
    if not config.get("allow_model_calls", False):
        raise RuntimeError("Training disabled: select an explicit local configuration")
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModel
    from .ner_model import NerModel, multilabel_loss
    from .ner import token_windows, predict_text
    cfg = config["ner"]
    seed = cfg.get("seed", 42)
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    base = local_directory(cfg["encoder_dir"])
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True, local_files_only=True,
                                               trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for offset alignment")
    encoder = AutoModel.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    model = NerModel(encoder, len(NER_LABELS), cfg.get("head_size", 64))
    device = config.get("device", "cpu")
    model.to(device)
    manifest = {"labels": list(NER_LABELS), "head_size": cfg.get("head_size", 64),
                "max_length": cfg.get("max_length", 384), "stride": cfg.get("stride", 64),
                "threshold": cfg.get("threshold", 0), "max_spans_per_window": 512, "seed": seed}
    train_records, dev_records = list(bio_records(train_path)), list(bio_records(dev_path))
    if not train_records or not dev_records:
        raise ValueError("Training and development data must both be nonempty")
    examples = []
    for text, gold in train_records:
        for inputs, offsets in token_windows(tokenizer, text, manifest["max_length"], manifest["stride"]):
            examples.append((inputs, offsets, gold))
    label_ids = {label: i for i, label in enumerate(NER_LABELS)}
    def collate(rows):
        inputs = tokenizer.pad([r[0] for r in rows], return_tensors="pt")
        length = inputs["input_ids"].shape[1]
        targets = torch.zeros(len(rows), len(NER_LABELS), length, length)
        for b, (_, offsets, gold) in enumerate(rows):
            starts = {s: i for i, (s, e) in enumerate(offsets) if e > s}
            ends = {e: i for i, (s, e) in enumerate(offsets) if e > s}
            for m in gold:
                if m.start in starts and m.end in ends:
                    targets[b, label_ids[m.label], starts[m.start], ends[m.end]] = 1
        return inputs, targets
    loader = DataLoader(examples, batch_size=cfg.get("batch_size", 4), shuffle=True,
                        collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg.get("encoder_lr", 2e-5)},
        {"params": model.pointer.parameters(), "lr": cfg.get("head_lr", 1e-3)}], weight_decay=0.01)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best, stale, history = -1.0, 0, []
    for epoch in range(cfg.get("epochs", 20)):
        model.train(); total = 0.0
        for inputs, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(**{k: v.to(device) for k, v in inputs.items()})
            loss = multilabel_loss(logits, targets.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); total += loss.item()
        model.eval()
        tp = predicted = actual = 0
        for text, gold in dev_records:
            guesses = predict_text(model, tokenizer, text, manifest, device)
            a = {(m.start, m.end, m.label) for m in gold}
            p = {(m.start, m.end, m.label) for m in guesses}
            tp += len(a & p); predicted += len(p); actual += len(a)
        precision = tp/predicted if predicted else 0
        recall = tp/actual if actual else 0
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0
        row = {"epoch": epoch+1, "loss": total/max(1, len(loader)),
               "precision": precision, "recall": recall, "f1": f1}
        history.append(row); print(row)
        if f1 > best:
            best, stale = f1, 0
            tokenizer.save_pretrained(out)
            model.encoder.save_pretrained(out/"encoder")
            torch.save(model.pointer.state_dict(), out/"pointer_state.pt")
            write_json(out/"manifest.json", manifest)
        else:
            stale += 1
        write_json(out/"history.json", history)
        if stale >= cfg.get("patience", 3):
            break
    return {"best_dev_f1": best, "checkpoint": str(out), "epochs": len(history)}
