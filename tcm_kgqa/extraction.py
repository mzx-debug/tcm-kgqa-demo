import re
from dataclasses import asdict
from .types import Entity, Evidence, Fact
from .schema import valid_relation, schema_for_prompt

def metadata_facts(doc):
    disease, syndrome = doc.metadata.get("lcd_name"), doc.metadata.get("norm_syndrome")
    if disease and syndrome:
        quote = "\n".join(f"[来源字段 {k}] {doc.metadata[k]}"
                          for k in ("lcd_name", "norm_syndrome"))
        # syndrome may occur between these two fields in retrieval_text; use separate proofs.
        proofs = [Evidence(doc.id, f"[来源字段 {k}] {doc.metadata[k]}", "source_metadata")
                  for k in ("lcd_name", "norm_syndrome")]
        yield Fact(Entity(disease, "DISEASE"), "DISEASE_SYNDROME",
                   Entity(syndrome, "SYNDROME"), proofs, doc.id, method="source_metadata")

def structured_formula_facts(doc):
    records = doc.formula_info
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list):
        return
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            continue
        herbs = row.get("ingredients")
        # Prose is NOT silently treated as a standard herb array.
        if not isinstance(herbs, list) or not all(isinstance(x, str) for x in herbs):
            continue
        formula = row["name"]
        for herb in herbs:
            if not herb or formula not in doc.text or herb not in doc.text:
                continue
            yield Fact(Entity(formula, "FORMULA"), "FORMULA_CONTAINS",
                       Entity(herb, "HERB"), [Evidence(doc.id, doc.text)],
                       doc.id, method="structured")

def composition_rules(doc, mentions):
    for formula in [m for m in mentions if m.kind == "FORMULA"]:
        tail = doc.text[formula.end:]
        match = re.match(r"\s*(?:[：:]\s*)?(?:组成|由)\s*[:：]?\s*([^。\n]+)", tail)
        if not match:
            continue
        body = match.group(1)
        if re.search(r"不含|去掉|禁用|忌用|删去|加减|去药|加药", body):
            continue  # ambiguous modifications go to contextual extraction
        start = formula.end + match.start(1)
        end = formula.end + match.end(1)
        quote = doc.text[formula.start:end]
        for herb in mentions:
            if herb.kind == "HERB" and start <= herb.start < herb.end <= end:
                yield Fact(Entity(formula.text, "FORMULA"), "FORMULA_CONTAINS",
                           Entity(herb.text, "HERB"), [Evidence(doc.id, quote)],
                           doc.id, method="rule")

def candidate_fact(doc, mentions, row):
    predicate = row.get("predicate", "")
    head, tail = row.get("subject", ""), row.get("object", "")
    head_kind, tail_kind = row.get("subject_kind", ""), row.get("object_kind", "")
    if not valid_relation(predicate, head_kind, tail_kind):
        raise ValueError("relation_type_or_direction")
    allowed = {(m.text, m.kind) for m in mentions}
    if (head, head_kind) not in allowed or (tail, tail_kind) not in allowed:
        raise ValueError("entity_not_in_ner_candidates")
    quote = row.get("evidence_quote", "")
    if not isinstance(quote, str) or not quote or quote not in doc.text:
        raise ValueError("evidence_not_in_source")
    if head not in quote or tail not in quote:
        raise ValueError("entities_not_in_evidence")
    polarity = row.get("polarity")
    if polarity not in ("positive", "negative"):
        raise ValueError("missing_or_invalid_polarity")
    return Fact(Entity(head, head_kind), predicate, Entity(tail, tail_kind),
                [Evidence(doc.id, quote)], doc.id, polarity,
                str(row.get("conditions", "")), "llm")

class RelationExtractor:
    def __init__(self, chat, include_metadata=True, verify=True):
        self.chat, self.include_metadata, self.verify = chat, include_metadata, verify

    def extract(self, doc, mentions):
        accepted, rejected = [], []
        if self.include_metadata:
            accepted.extend(metadata_facts(doc))
        accepted.extend(structured_formula_facts(doc))
        accepted.extend(composition_rules(doc, mentions))
        payload = {"text": doc.text, "source_kind": doc.source_kind,
                   "entities": [{"text": m.text, "kind": m.kind, "start": m.start, "end": m.end}
                                for m in mentions],
                   "schema": schema_for_prompt(),
                   "fixture": doc.metadata.get("fixture", False),
                   "fixture_relations": doc.metadata.get("fixture_relations", [])}
        result = self.chat.complete("relations", payload)
        rows = result.get("relations")
        if not isinstance(rows, list):
            raise ValueError("Relation response must contain a relations array")
        for row in rows:
            try:
                fact = candidate_fact(doc, mentions, row)
                if self.verify:
                    checked = self.chat.complete("verify", {"text": doc.text, "fact": row,
                                                           "schema": schema_for_prompt()})
                    if checked.get("verdict") != "supported":
                        raise ValueError("verification_" + str(checked.get("verdict")))
                accepted.append(fact)
            except (ValueError, TypeError, KeyError) as exc:
                rejected.append({"doc_id": doc.id, "candidate": row, "reason": str(exc)})
        return accepted, rejected
