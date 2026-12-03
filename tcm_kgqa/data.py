"""Adapters read only user-supplied local files. No download functionality."""
from pathlib import Path
from collections import Counter
import json
import zipfile
from .types import Document, Mention, stable_id
from .io import read_records, parse_records
from .schema import NER_LABELS

def bio_records(path):
    """Preserve character fields, O/0, final record and IOB1-style starts."""
    chars, tags = [], []
    def convert():
        text, mentions, active, start = "".join(chars), [], None, 0
        offset = 0
        for token, tag in list(zip(chars, tags)) + [("", "O")]:
            current = tag[2:] if tag.startswith(("B-", "I-")) else None
            if current is not None and current not in NER_LABELS:
                raise ValueError(f"Unknown NER label: {current}")
            begins = current is not None and (tag.startswith("B-") or current != active)
            if active is not None and (current != active or begins):
                mentions.append(Mention(text[start:offset], active, start, offset))
                active = None
            if current is not None and (active is None or begins):
                active, start = current, offset
            offset += len(token)
        return text, mentions
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, raw in enumerate(stream, 1):
            line = raw.rstrip("\r\n")
            if not line.strip():
                if chars:
                    yield convert()
                    chars, tags = [], []
                continue
            parts = line.rsplit("\t", 1)
            if len(parts) != 2:
                parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                raise ValueError(f"{path}:{number}: expected character and label")
            char, tag = parts
            # Empty outside-label token contributes no character; retain original file.
            chars.append(char)
            tags.append("O" if tag.strip() in ("0", "O") else tag.strip())
    if chars:
        yield convert()

def _tcm_rows(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            # Never extract archives to disk or execute archive contents.
            for name in ("train.json", "dev.json"):
                if name in archive.namelist():
                    if archive.getinfo(name).file_size > 250_000_000:
                        raise ValueError("Archive member exceeds demo size limit")
                    for index, row in enumerate(parse_records(archive.read(name).decode("utf-8-sig"), f"{path}!{name}")):
                        yield name, index, row
    else:
        for index, row in enumerate(read_records(path)):
            yield path.name, index, row

def tcm_sd_documents(path):
    for filename, index, row in _tcm_rows(path):
        if "description" not in row or "detection" not in row:
            raise ValueError("Expected TCM-SD source records, not QA records")
        body = "\n".join(f"[{label}] {row.get(key, '')}" for label, key in
                         (("主诉", "chief_complaint"), ("病情", "description"), ("诊查", "detection")))
        metadata = {key: row.get(key, "") for key in
                    ("lcd_id", "lcd_name", "syndrome", "norm_syndrome")}
        metadata.update(source_file=filename, source_index=index,
                        source_record_hash=stable_id(row.get("user_id", ""), filename, index))
        yield Document("sd_" + stable_id(filename, index, body), body, "case",
                       "TCM-SD公开病例", metadata)

def classic_documents(path):
    for index, row in enumerate(read_records(path)):
        if not row.get("text"):
            raise ValueError("Classic record must contain original text")
        formula = row.get("formula")
        body = str(row["text"])
        # Actual formula payload may be prose: do not assume an ingredients list.
        if formula:
            extra = formula if isinstance(formula, str) else json.dumps(formula, ensure_ascii=False)
            if extra not in body:
                body += "\n[来源附带方剂信息]\n" + extra
        metadata = {key: row.get(key) for key in
                    ("book", "chapter", "section", "clause_no") if row.get(key) is not None}
        title = " / ".join(str(metadata[k]) for k in ("book", "chapter", "section") if k in metadata)
        yield Document("classic_" + stable_id(row.get("id", index), body), body,
                       "classic", title, metadata, formula)

def bio_documents(path):
    for index, (text, _) in enumerate(bio_records(path)):
        # Gold spans deliberately not included in graph input.
        yield Document("ner_source_" + stable_id(Path(path).name, index, text), text,
                       "case", "公开NER原文", {"source_file": Path(path).name})

def qa_records(path, task):
    for index, row in enumerate(read_records(path)):
        if task not in ("diagnosis", "treatment", "knowledge"):
            raise ValueError("Unknown QA task")
        yield {"id": f"{task}_{row.get('id', index)}", "task": task,
               "question": row["question"],
               "reference": row.get("answer", row.get("points", "")),
               "source": row.get("source", "")}

def deduplicate_documents(documents):
    seen = set()
    for doc in documents:
        key = stable_id(doc.source_kind, doc.retrieval_text())
        if key not in seen:
            seen.add(key)
            yield doc
