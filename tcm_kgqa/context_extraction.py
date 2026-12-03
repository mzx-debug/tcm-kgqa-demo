"""Source-aware relation extraction; field-derived entities remain distinct from NER."""
import re
from .types import Entity,Evidence,Fact
from .schema import valid_relation,schema_for_prompt
from .extraction import candidate_fact,metadata_facts,composition_rules,structured_formula_facts

def source_candidates(doc):
    result={}
    for field,kind in (("lcd_name","DISEASE"),("norm_syndrome","SYNDROME")):
        value=doc.metadata.get(field)
        if isinstance(value,str) and value.strip():
            result[(value,kind)]=field
    return result

def source_quote(text, quote):
    """Restore layout-only differences while preserving every medical character."""
    if not isinstance(quote,str) or not quote:
        raise ValueError("evidence_not_in_source")
    if quote in text:return quote
    positions=[i for i,c in enumerate(text) if not c.isspace()]
    plain="".join(text[i] for i in positions)
    wanted="".join(c for c in quote if not c.isspace())
    if not wanted:raise ValueError("evidence_not_in_source")
    start=plain.find(wanted)
    if start<0 or plain.find(wanted,start+1)>=0:
        raise ValueError("evidence_not_in_source")
    return text[positions[start]:positions[start+len(wanted)-1]+1]

def context_candidate_fact(doc,mentions,row):
    if not isinstance(row,dict):
        raise ValueError("relation_not_an_object")
    row=dict(row)
    conditions=row.get("conditions")
    if conditions is None:conditions=""
    if not isinstance(conditions,str):raise ValueError("conditions_not_a_string")
    if conditions:conditions=source_quote(doc.text,conditions)
    row["conditions"]=conditions
    row["evidence_quote"]=source_quote(doc.text,row.get("evidence_quote"))
    ner={(m.text,m.kind) for m in mentions}
    endpoints=[(row.get("subject"),row.get("subject_kind")),
               (row.get("object"),row.get("object_kind"))]
    if not valid_relation(row.get("predicate"),endpoints[0][1],endpoints[1][1]):
        raise ValueError("relation_type_or_direction")
    if all(endpoint in ner for endpoint in endpoints):
        fact=candidate_fact(doc,mentions,row)
    else:
        fields=source_candidates(doc)
        if any(endpoint not in ner and endpoint not in fields for endpoint in endpoints):
            raise ValueError("entity_not_in_source_candidates")
        quote=row.get("evidence_quote")
        if not isinstance(quote,str) or not quote or quote not in doc.text:
            raise ValueError("evidence_not_in_source")
        if not any(endpoint in ner for endpoint in endpoints):
            raise ValueError("field_only_relation_is_already_structured")
        proofs=[Evidence(doc.id,quote,"text")]
        for name,kind in endpoints:
            if (name,kind) in ner:
                if name not in quote:raise ValueError("entities_not_in_evidence")
            else:
                field=fields[(name,kind)]
                proofs.append(Evidence(doc.id,name,field))
        polarity=row.get("polarity")
        if polarity not in ("positive","negative"):raise ValueError("invalid_polarity")
        fact=Fact(Entity(*endpoints[0]),row["predicate"],Entity(*endpoints[1]),
                  proofs,doc.id,polarity,str(row.get("conditions","")),"llm_source_context")
    conditions=row.get("conditions","")
    if not isinstance(conditions,str):
        raise ValueError("conditions_not_a_string")
    if conditions and conditions not in doc.text:
        raise ValueError("condition_not_in_source")
    if row.get("predicate")=="DISEASE_SYNDROME" and any(mark in row["evidence_quote"] for mark in ("?","？","待查","疑似","考虑","不除外","可能")):
        raise ValueError("uncertain_diagnosis_context")
    return fact

def validated_verdicts(value,expected_ids):
    rows=value.get("verdicts")
    if not isinstance(rows,list):raise ValueError("batch_verdicts_missing")
    result={}
    for row in rows:
        if not isinstance(row,dict):raise ValueError("invalid_verdict_row")
        key=row.get("id");verdict=row.get("verdict")
        if type(key) is not int or key not in expected_ids or key in result:
            raise ValueError("invalid_or_duplicate_verdict_id")
        if verdict not in ("supported","contradicted","insufficient"):
            raise ValueError("unknown_verdict")
        result[key]=verdict
    if set(result)!=set(expected_ids):raise ValueError("incomplete_batch_verdicts")
    return result

class ContextRelationExtractor:
    def __init__(self,chat,batch_size=8):
        self.chat,self.batch_size=chat,batch_size

    def extract(self,doc,mentions):
        accepted=list(metadata_facts(doc))
        accepted.extend(structured_formula_facts(doc))
        accepted.extend(composition_rules(doc,mentions))
        fields={field:doc.metadata[field] for field in source_candidates(doc).values()}
        field_entities=[{"text":name,"kind":kind,"source_field":field,"origin":"source_field"}
                        for (name,kind),field in source_candidates(doc).items()]
        payload={"text":doc.text,"source_kind":doc.source_kind,"source_fields":fields,
                 "entities":[{"text":m.text,"kind":m.kind,"start":m.start,"end":m.end,
                              "origin":"ner"} for m in mentions],
                 "field_entities":field_entities,"schema":schema_for_prompt(),
                 "instructions":"Use NER and explicitly typed field entities only. A source diagnosis may link to a manifestation supported by this same record. Keep negation and context. Use conditions as an empty string when absent. Use a short exact clinical quote, preferably one sentence; field evidence is recorded separately. Do not manufacture absent treatments or formulas."}
        response=self.chat.complete("relations",payload)
        rows=response.get("relations")
        if not isinstance(rows,list):raise ValueError("relations_array_missing")
        valid=[];rejected=[]
        for index,row in enumerate(rows):
            try:
                fact=context_candidate_fact(doc,mentions,row)
                clean={**row,"conditions":fact.conditions,"evidence_quote":next(e.quote for e in fact.evidence if e.field=="text")}
                valid.append((index,clean,fact))
            except (ValueError,TypeError,KeyError) as exc:
                rejected.append({"doc_id":doc.id,"candidate":row,"reason":str(exc)})
        for start in range(0,len(valid),self.batch_size):
            batch=valid[start:start+self.batch_size]
            response=self.chat.complete("verify_batch",{
                "text":doc.text,"source_fields":fields,"schema":schema_for_prompt(),
                "candidates":[{"id":local_id,"fact":row} for local_id,(i,row,fact) in enumerate(batch)]})
            try:
                verdicts=validated_verdicts(response,set(range(len(batch))))
            except ValueError as exc:
                rejected.extend({"doc_id":doc.id,"candidate":row,"reason":"invalid_verification_batch:"+str(exc),"verification_response":response} for index,row,fact in batch)
                continue
            for local_id,(index,row,fact) in enumerate(batch):
                if verdicts[local_id]=="supported":accepted.append(fact)
                else:rejected.append({"doc_id":doc.id,"candidate":row,
                                      "reason":"verification_"+verdicts[local_id]})
        return accepted,rejected

def mention_quote(text, mention):
    boundaries="。；;\n"
    start=max(text.rfind(mark,0,mention.start) for mark in boundaries)+1
    stops=[p for mark in boundaries if (p:=text.find(mark,mention.end))>=0]
    end=min(stops)+1 if stops else len(text)
    start=max(start,mention.start-70)
    end=min(end,mention.end+70)
    return text[start:end]

def manifestation_polarity(text, mention):
    """Conservative local negation cue; the model must still select and verify."""
    if re.match(r"^(?:[?\uff1f]|\u5f85\u67e5)",text[mention.end:]):return None
    prefix=text[max(0,mention.start-40):mention.start]
    prefix=re.split(r"[,\uff0c;\uff1b\u3002!?\uff01\uff1f\n]",prefix)[-1]
    prefix=re.sub(r"(?:\u65e0|\u672a\u89c1)(?:\u660e\u663e)?\u8bf1\u56e0","",prefix)
    pattern=r"\u5426\u8ba4|\u672a\u89c1|\u4e0d\u4f34|\u6ca1\u6709|\u672a\u8bc9|\u65e0|\b(?:denies|denied|without|no)\b"
    cues=list(re.finditer(pattern,prefix,flags=re.I))
    if cues:
        rest=prefix[cues[-1].end():]
        if re.search(r"\u4f46|\u800c|\u51fa\u73b0|\u4f34\u6709|\bbut\b|\bhowever\b",rest,flags=re.I):return "positive"
        if len(rest)>24:return None
        return "negative"
    suffix=text[mention.end:mention.end+10]
    if re.match(r"\s*(?:\([ -]\)|\uff08[ -]\uff09|\u9634\u6027)",suffix):return "negative"
    return "positive"

class CandidateRelationExtractor(ContextRelationExtractor):
    """The model selects signed propositions; endpoints and evidence stay fixed."""
    def extract(self, doc, mentions):
        accepted=list(metadata_facts(doc))
        accepted.extend(structured_formula_facts(doc))
        accepted.extend(composition_rules(doc,mentions))
        rejected=[];syndrome=doc.metadata.get("norm_syndrome");candidates=[];manifestations=[]
        if isinstance(syndrome,str) and syndrome.strip():
            for mention in mentions:
                if mention.kind not in ("SYMPTOM","TONGUE","PULSE"):continue
                polarity=manifestation_polarity(doc.text,mention)
                if polarity is None:continue
                base={"subject":syndrome,"subject_kind":"SYNDROME",
                      "predicate":"SYNDROME_MANIFESTATION","object":mention.text,
                      "object_kind":mention.kind,"evidence_quote":mention_quote(doc.text,mention)}
                mention_id=len(manifestations)
                manifestations.append({"mention_id":mention_id,"text":mention.text,"kind":mention.kind,
                    "context":doc.text[max(0,mention.start-28):min(len(doc.text),mention.end+28)]})
                candidates.append({**base,"polarity":polarity,"mention_id":mention_id})
        if candidates:
            response=self.chat.complete("select_relations",{
                "text":doc.text,"source_fields":{k:doc.metadata.get(k) for k in ("lcd_name","norm_syndrome")},
                "subject":{"name":syndrome,"kind":"SYNDROME"},"manifestations":manifestations,
                "candidates":[{"id":i,"mention_id":row["mention_id"],"polarity":row["polarity"]}
                               for i,row in enumerate(candidates)],
                "required_output":{"selected":[0,3]},
                "instructions":"Select candidate proposition IDs only. Each candidate fixes the manifestation and the sign derived from local source cues. Do not change the sign. Select only propositions that the full clinical context supports. Include current abnormal manifestations and relevant tongue/pulse findings. Skip historical resolved symptoms, relatives, hypothetical diagnoses and routine normal examinations. A negative phrase that is itself a symptom name must be interpreted as that exact name. Return JSON selected integer candidate IDs, never mention IDs. An empty selection is allowed."})
            selected=response.get("selected")
            if not isinstance(selected,list):raise ValueError("selected_array_missing")
            valid=[];seen=set()
            for decision in selected:
                try:
                    if type(decision) is int:index=decision;conditions=""
                    elif isinstance(decision,dict):index=decision.get("id");conditions=decision.get("conditions","")
                    else:raise ValueError("invalid_selection")
                    if type(index) is not int or index<0 or index>=len(candidates) or index in seen:raise ValueError("invalid_selection_id")
                    seen.add(index);row={**candidates[index],"conditions":conditions}
                    if isinstance(decision,dict) and decision.get("polarity",row["polarity"])!=row["polarity"]:
                        raise ValueError("polarity_conflicts_with_proposition")
                    fact=context_candidate_fact(doc,mentions,row)
                    valid.append((row,fact))
                except (ValueError,TypeError,KeyError) as exc:
                    rejected.append({"doc_id":doc.id,"candidate":decision,"reason":str(exc)})
            counts={}
            for row,fact in valid:counts[row["mention_id"]]=counts.get(row["mention_id"],0)+1
            conflicts=[(row,fact) for row,fact in valid if counts[row["mention_id"]]>1]
            rejected.extend({"doc_id":doc.id,"candidate":row,"reason":"conflicting_signed_selections"} for row,f in conflicts)
            valid=[(row,fact) for row,fact in valid if counts[row["mention_id"]]==1]
            for start in range(0,len(valid),self.batch_size):
                group=valid[start:start+self.batch_size]
                response=self.chat.complete("verify_batch",{"text":doc.text,
                    "source_fields":{"norm_syndrome":syndrome},"schema":schema_for_prompt(),
                    "candidates":[{"id":i,"fact":row} for i,(row,fact) in enumerate(group)]})
                try:
                    verdicts=validated_verdicts(response,set(range(len(group))))
                except ValueError as exc:
                    rejected.extend({"doc_id":doc.id,"candidate":row,"reason":"invalid_verification_batch:"+str(exc),"verification_response":response} for row,fact in group)
                    continue
                for i,(row,fact) in enumerate(group):
                    if verdicts[i]=="supported":accepted.append(fact)
                    else:rejected.append({"doc_id":doc.id,"candidate":row,"reason":"verification_"+verdicts[i]})
        kinds={m.kind for m in mentions}
        if "TREATMENT" in kinds or ("FORMULA" in kinds and bool(kinds&{"HERB","DISEASE","SYNDROME"})) or {"DISEASE","SYNDROME"}<=kinds:
            other,fails=super().extract(doc,mentions)
            accepted.extend(f for f in other if f.method not in ("source_metadata","structured","rule") and f.predicate!="SYNDROME_MANIFESTATION")
            rejected.extend(fails)
        return accepted,rejected
