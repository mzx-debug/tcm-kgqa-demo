import json
from dataclasses import asdict
from pathlib import Path

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON") from exc

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            value = asdict(row) if hasattr(row, "__dataclass_fields__") else row
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")

def parse_records(text, source="<text>"):
    """Accept JSON arrays/wrappers and JSON lines independently of file suffix."""
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{number}: invalid JSON record") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{source}:{number}: expected an object")
            yield row
        return
    if isinstance(rows, dict) and "data" in rows:
        rows = rows["data"]
    elif isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{source}: expected a JSON array or JSONL objects")
    yield from rows


def read_records(path):
    if Path(path).suffix.lower() == ".jsonl":
        yield from read_jsonl(path)
    else:
        yield from parse_records(Path(path).read_text(encoding="utf-8-sig"), str(path))
