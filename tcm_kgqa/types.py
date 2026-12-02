from __future__ import annotations
from dataclasses import dataclass, field, asdict
from hashlib import sha256
import json
import unicodedata

def stable_id(*parts):
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode("utf-8")).hexdigest()[:24]

def norm_text(text):
    # Preserve medical negation, numerals, doses and formulation differences.
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())

@dataclass
class Document:
    id: str
    text: str
    source_kind: str
    title: str = ""
    metadata: dict = field(default_factory=dict)
    formula_info: object = None

    def retrieval_text(self):
        extra = []
        for key in ("lcd_name", "syndrome", "norm_syndrome"):
            if self.metadata.get(key):
                extra.append(f"[来源字段 {key}] {self.metadata[key]}")
        return self.text + (("\n" + "\n".join(extra)) if extra else "")

@dataclass
class Mention:
    text: str
    label: str
    start: int
    end: int

    @property
    def kind(self):
        from .schema import NER_TO_KIND
        return NER_TO_KIND[self.label]

@dataclass(frozen=True)
class Entity:
    name: str
    kind: str

    @property
    def id(self):
        return stable_id(self.kind, norm_text(self.name))

@dataclass
class Evidence:
    doc_id: str
    quote: str
    field: str = "text"

    @property
    def id(self):
        return "ev_" + stable_id(self.doc_id, self.field, self.quote)

@dataclass
class Fact:
    subject: Entity
    predicate: str
    object: Entity
    evidence: list[Evidence]
    scope: str
    polarity: str = "positive"
    conditions: str = ""
    method: str = "llm"

    @property
    def id(self):
        return stable_id(self.subject.id, self.predicate, self.object.id,
                         self.scope, self.polarity, norm_text(self.conditions))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, item):
        return cls(subject=Entity(**item["subject"]), predicate=item["predicate"],
                   object=Entity(**item["object"]),
                   evidence=[Evidence(**e) for e in item["evidence"]],
                   scope=item["scope"], polarity=item.get("polarity", "positive"),
                   conditions=item.get("conditions", ""), method=item.get("method", "llm"))

def merge_facts(facts):
    """Aggregate evidence, but never merge different cases/conditions/polarities."""
    merged = {}
    for fact in facts:
        if fact.id not in merged:
            merged[fact.id] = Fact.from_dict(fact.to_dict())
        else:
            old = merged[fact.id]
            evidence = {e.id: e for e in old.evidence + fact.evidence}
            old.evidence = list(evidence.values())
    return list(merged.values())
