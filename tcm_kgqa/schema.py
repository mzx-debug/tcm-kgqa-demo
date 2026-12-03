"""Medical concepts, original NER labels, and allowed semantic relations."""
NER_LABELS = ("TCMDT", "WMDT", "TCMS", "UD", "PC", "TC", "WMS",
              "TCMSY", "TCMTM", "TCMP", "CMM")
NER_TO_KIND = {
    "TCMDT": "DISEASE", "WMDT": "DISEASE", "TCMS": "SYNDROME",
    "WMS": "SYMPTOM", "UD": "SYMPTOM", "PC": "PULSE", "TC": "TONGUE",
    "TCMSY": "SYMPTOM", "TCMTM": "TREATMENT", "TCMP": "FORMULA", "CMM": "HERB",
}
KIND_NAMES = {"DISEASE": "病名", "SYNDROME": "证候", "SYMPTOM": "症状",
              "TONGUE": "舌象", "PULSE": "脉象", "TREATMENT": "治法",
              "FORMULA": "方剂", "HERB": "中药"}
# code: (Chinese name, allowed subject types, allowed object types)
RELATIONS = {
    "DISEASE_SYNDROME": ("病证关联", {"DISEASE"}, {"SYNDROME"}),
    "SYNDROME_MANIFESTATION": ("证候表现", {"SYNDROME"}, {"SYMPTOM", "TONGUE", "PULSE"}),
    "SYNDROME_TREATMENT": ("辨证治法", {"SYNDROME"}, {"TREATMENT"}),
    "TREATMENT_FORMULA": ("治法用方", {"TREATMENT"}, {"FORMULA"}),
    "FORMULA_SYNDROME": ("方证关联", {"FORMULA"}, {"SYNDROME"}),
    "FORMULA_DISEASE": ("方病关联", {"FORMULA"}, {"DISEASE"}),
    "FORMULA_CONTAINS": ("方剂组成", {"FORMULA"}, {"HERB"}),
}
def valid_relation(predicate, subject_kind, object_kind):
    spec = RELATIONS.get(predicate)
    return bool(spec and subject_kind in spec[1] and object_kind in spec[2])

def schema_for_prompt():
    return [{"code": k, "name": v[0], "subject_types": sorted(v[1]),
             "object_types": sorted(v[2])} for k, v in RELATIONS.items()]
