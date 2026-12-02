"""Entirely fictional data for offline wiring tests, never for medical evaluation."""
from .types import Document

LEXICON = {"病名甲": "TCMDT", "证候甲": "TCMSY", "症状甲": "TCMS", "舌象甲": "TC",
           "脉象甲": "PC", "治法甲": "TCMTM", "方剂甲": "TCMP",
           "药材乙": "CMM", "药材丙": "CMM"}

def candidate(head, head_kind, predicate, tail, tail_kind, quote):
    return {"subject": head, "subject_kind": head_kind, "predicate": predicate,
            "object": tail, "object_kind": tail_kind, "evidence_quote": quote,
            "polarity": "positive", "conditions": ""}

def demo_documents():
    classic = "方剂甲组成：药材乙、药材丙。方剂甲用于证候甲。证候甲表现为症状甲，治法为治法甲。"
    case = "病名甲，辨证为证候甲。症状甲，舌象甲，脉象甲。采用治法甲，处方为方剂甲。"
    first = [
        candidate("方剂甲", "FORMULA", "FORMULA_SYNDROME", "证候甲", "SYNDROME", "方剂甲用于证候甲。"),
        candidate("证候甲", "SYNDROME", "SYNDROME_MANIFESTATION", "症状甲", "SYMPTOM",
                  "证候甲表现为症状甲，治法为治法甲。"),
        candidate("证候甲", "SYNDROME", "SYNDROME_TREATMENT", "治法甲", "TREATMENT",
                  "证候甲表现为症状甲，治法为治法甲。"),
    ]
    second = [
        candidate("病名甲", "DISEASE", "DISEASE_SYNDROME", "证候甲", "SYNDROME", case),
        candidate("治法甲", "TREATMENT", "TREATMENT_FORMULA", "方剂甲", "FORMULA", case),
        candidate("方剂甲", "FORMULA", "FORMULA_DISEASE", "病名甲", "DISEASE", case),
        candidate("证候甲", "SYNDROME", "SYNDROME_MANIFESTATION", "舌象甲", "TONGUE", case),
        candidate("证候甲", "SYNDROME", "SYNDROME_MANIFESTATION", "脉象甲", "PULSE", case),
    ]
    return [
        Document("fictional_classic", classic, "classic", "虚构典籍甲",
                 {"fixture": True, "fixture_relations": first},
                 {"name": "方剂甲", "ingredients": ["药材乙", "药材丙"]}),
        Document("fictional_case", case, "case", "虚构医案甲",
                 {"fixture": True, "fixture_relations": second}),
    ]

def demo_questions():
    query = "病名甲、症状甲、舌象甲、脉象甲。"
    return [
        {"id": "demo_diagnosis", "task": "diagnosis", "question": query,
         "reference": {"疾病名称": "病名甲", "证名": "证候甲", "病位证素": "", "病性证素": ""}},
        {"id": "demo_treatment", "task": "treatment", "question": query,
         "reference": {"治法": "治法甲", "方剂": "方剂甲", "药物组成": "药材乙、药材丙"}},
        {"id": "demo_knowledge", "task": "knowledge",
         "question": "文献中与证候甲相关的方剂及其组成是什么？",
         "reference": "方剂甲包含药材乙、药材丙。"},
    ]
