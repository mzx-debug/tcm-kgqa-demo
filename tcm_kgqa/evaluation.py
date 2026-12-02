"""Transparent baseline metrics. These are not clinical validity judgments."""
import csv
import json
import random
import re
from collections import Counter, defaultdict
from .types import norm_text, stable_id

def prf(predicted, gold):
    predicted, gold = set(predicted), set(gold)
    if not predicted and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = len(predicted & gold)
    p = tp/len(predicted) if predicted else 0
    r = tp/len(gold) if gold else 0
    return {"precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0}

def char_f1(prediction, reference):
    if not isinstance(prediction, str):
        prediction = json.dumps(prediction, ensure_ascii=False, sort_keys=True)
    if not isinstance(reference, str):
        reference = json.dumps(reference, ensure_ascii=False, sort_keys=True)
    a, b = Counter(re.sub(r"\s+", "", norm_text(prediction))), Counter(re.sub(r"\s+", "", norm_text(reference)))
    if not a and not b:
        return 1.0
    hit = sum((a & b).values())
    p, r = hit/(sum(a.values()) or 1), hit/(sum(b.values()) or 1)
    return 2*p*r/(p+r) if p+r else 0

def terms(value):
    if isinstance(value, list):
        return {norm_text(x) for x in value if str(x).strip()}
    if not value:
        return set()
    return {norm_text(x) for x in re.split(r"[、,，;；\n]+", str(value)) if x.strip()}

def group_qa(rows, dev_ratio=0.2, seed=42):
    if not 0 < dev_ratio < 1:
        raise ValueError("dev_ratio must lie between zero and one")
    grouped = defaultdict(list)
    for row in rows:
        # All tasks sharing the same source vignette are assigned together.
        key = re.sub(r"\s+", "", norm_text(row["question"]))
        grouped[key].append(dict(row))
    strata = defaultdict(list)
    for key, group in grouped.items():
        bucket = "clinical" if any(x["task"] in ("diagnosis", "treatment") for x in group) else "knowledge"
        strata[bucket].append(key)
    result = {"dev": [], "test": []}
    rng = random.Random(seed)
    for keys in strata.values():
        keys.sort(); rng.shuffle(keys)
        n = round(len(keys)*dev_ratio)
        if len(keys) > 1:
            n = min(len(keys)-1, max(1, n))
        for i, key in enumerate(keys):
            split = "dev" if i < n else "test"
            for row in grouped[key]:
                row.update(group_id=stable_id(key), split=split)
                result[split].append(row)
    return result

def evaluate(questions, predictions):
    by_id = {p["id"]: p for p in predictions}
    if len(by_id) != len(predictions):
        raise ValueError("Duplicate prediction IDs")
    scores = defaultdict(lambda: defaultdict(list))
    failures = defaultdict(int)
    for row in questions:
        task = row["task"]
        pred = by_id.get(row["id"], {})
        if pred.get("status") in ("error", "invalid_citation") or not pred:
            failures[task] += 1
        answer, gold = pred.get("answer", ""), row["reference"]
        scores[task]["char_f1"].append(char_f1(answer, gold))
        if task in ("diagnosis", "treatment"):
            fields = ("疾病名称", "证名", "病位证素", "病性证素") if task == "diagnosis" else ("治法", "方剂", "药物组成")
            for key in fields:
                a = terms(answer.get(key, "")) if isinstance(answer, dict) else set()
                b = terms(gold.get(key, "")) if isinstance(gold, dict) else set()
                values = prf(a, b)
                for metric, value in values.items():
                    scores[task][key+"_"+metric].append(value)
                scores[task][key+"_exact"].append(float(a == b))
        scores[task]["refusal"].append(float(pred.get("status") == "insufficient_evidence"))
    return {task: {"n": len(fields["char_f1"]), "failures": failures[task],
                   **{key: sum(values)/len(values) for key, values in fields.items()}}
            for task, fields in scores.items()}

def export_review(questions, predictions, path):
    lookup = {q["id"]: q for q in questions}
    with open(path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "task", "question", "prediction", "reference", "evidence",
                         "correctness_0_2", "citation_support", "reviewer", "notes"])
        for p in predictions:
            q = lookup[p["id"]]
            writer.writerow([p["id"], q["task"], q["question"],
                             json.dumps(p.get("answer"), ensure_ascii=False),
                             json.dumps(q["reference"], ensure_ascii=False),
                             json.dumps(p.get("evidence", []), ensure_ascii=False), "", "", "", ""])

def overlap_candidates(documents, questions, min_chars=40):
    result = []
    for q in questions:
        text = re.sub(r"\s+", "", norm_text(q["question"]))
        if len(text) < min_chars:
            continue
        for d in documents:
            body = re.sub(r"\s+", "", norm_text(d.retrieval_text()))
            if text in body:
                result.append({"qa_id": q["id"], "doc_id": d.id, "reason": "question_contained"})
    return result


def evaluate_relations(gold, predicted, include_source_metadata=False):
    def key(row):
        return (row["subject"]["kind"], norm_text(row["subject"]["name"]),
                row["predicate"], row["object"]["kind"], norm_text(row["object"]["name"]),
                row["scope"], row.get("polarity", "positive"), norm_text(row.get("conditions", "")))
    eligible = [p for p in predicted if include_source_metadata or p.get("method") != "source_metadata"]
    result = prf({key(p) for p in eligible}, {key(g) for g in gold})
    result.update(gold_assertions=len({key(g) for g in gold}),
                  predicted_assertions=len({key(p) for p in eligible}),
                  source_metadata_included=include_source_metadata)
    return result
