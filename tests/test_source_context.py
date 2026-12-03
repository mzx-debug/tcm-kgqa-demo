import unittest
from tcm_kgqa.types import Document,Mention
from tcm_kgqa.context_extraction import context_candidate_fact,validated_verdicts,ContextRelationExtractor

class SourceContextTests(unittest.TestCase):
    def example(self):
        doc=Document("case1","patient has symptomA and symptomB","case",
                     metadata={"norm_syndrome":"SyndromeA"})
        mentions=[Mention("symptomA","TCMSY",12,20),Mention("symptomB","TCMSY",25,33)]
        row={"subject":"SyndromeA","subject_kind":"SYNDROME","predicate":"SYNDROME_MANIFESTATION",
             "object":"symptomA","object_kind":"SYMPTOM","evidence_quote":doc.text,
             "polarity":"positive","conditions":""}
        return doc,mentions,row
    def test_field_diagnosis_keeps_field_provenance(self):
        doc,mentions,row=self.example();fact=context_candidate_fact(doc,mentions,row)
        self.assertEqual(fact.method,"llm_source_context")
        self.assertEqual([p.field for p in fact.evidence],["text","norm_syndrome"])
        self.assertNotIn("SyndromeA",doc.text)
        self.assertEqual(fact.evidence[1].quote,doc.metadata["norm_syndrome"])
    def test_unprovided_diagnosis_is_rejected(self):
        doc,mentions,row=self.example();row["subject"]="InventedSyndrome"
        with self.assertRaises(ValueError):context_candidate_fact(doc,mentions,row)
    def test_conditions_must_be_in_clinical_text(self):
        doc,mentions,row=self.example();row["conditions"]="invented restriction"
        with self.assertRaises(ValueError):context_candidate_fact(doc,mentions,row)
    def test_missing_duplicate_and_unknown_verdicts_are_rejected(self):
        invalid=[{"verdicts":[]},{"verdicts":[{"id":0,"verdict":"supported"},{"id":0,"verdict":"supported"}]},
                 {"verdicts":[{"id":0,"verdict":"yes"}]}]
        for value in invalid:
            with self.assertRaises(ValueError):validated_verdicts(value,{0})
    def test_batch_verdicts_filter_individual_facts(self):
        doc,mentions,row=self.example()
        row2={**row,"object":"symptomB"}
        class Chat:
            def complete(self,task,payload):
                if task=="relations":return {"relations":[row,row2]}
                return {"verdicts":[{"id":0,"verdict":"supported"},{"id":1,"verdict":"contradicted"}]}
        facts,rejected=ContextRelationExtractor(Chat()).extract(doc,mentions)
        self.assertEqual(len(facts),1);self.assertEqual(facts[0].object.name,"symptomA")
        self.assertEqual(rejected[0]["reason"],"verification_contradicted")

    def test_null_conditions_mean_no_additional_condition(self):
        doc,mentions,row=self.example();row["conditions"]=None
        fact=context_candidate_fact(doc,mentions,row)
        self.assertEqual(fact.conditions,"")

    def test_layout_only_quote_changes_are_restored_to_original(self):
        doc,mentions,row=self.example();doc.text="patient has\n symptomA and symptomB"
        fact=context_candidate_fact(doc,mentions,row)
        self.assertEqual(fact.evidence[0].quote,doc.text)
        row["evidence_quote"]="patient has invented symptomA"
        with self.assertRaises(ValueError):context_candidate_fact(doc,mentions,row)

    def test_syndrome_and_symptom_label_contract(self):
        self.assertEqual(Mention("syndrome","TCMS",0,8).kind,"SYNDROME")
        self.assertEqual(Mention("symptom","TCMSY",0,7).kind,"SYMPTOM")

    def test_verification_ids_restart_within_each_batch(self):
        doc,mentions,row=self.example();seen=[]
        class Chat:
            def complete(self,task,payload):
                if task=="relations":return {"relations":[dict(row) for _ in range(3)]}
                ids=[item["id"] for item in payload["candidates"]];seen.append(ids)
                return {"verdicts":[{"id":i,"verdict":"supported"} for i in ids]}
        facts,rejected=ContextRelationExtractor(Chat(),batch_size=2).extract(doc,mentions)
        self.assertEqual(seen,[[0,1],[0]])
        self.assertEqual(len(facts),3);self.assertEqual(rejected,[])

    def test_pipeline_can_enable_source_context_extraction(self):
        import tempfile
        from unittest.mock import patch
        from tcm_kgqa.pipeline import build_graph
        doc,mentions,row=self.example();doc.metadata["fixture"]=True
        class Ner:
            def predict(self,text):return mentions
        class Chat:
            def complete(self,task,payload):
                if task=="relations":return {"relations":[row]}
                return {"verdicts":[{"id":0,"verdict":"supported"}]}
        with tempfile.TemporaryDirectory() as folder:
            with patch("tcm_kgqa.pipeline.ner_provider",return_value=Ner()), patch("tcm_kgqa.pipeline.chat_provider",return_value=Chat()):
                graph,report=build_graph({"extraction":{"source_field_entities":True}},[doc],folder)
            self.assertEqual(len(graph.facts),1)
            self.assertEqual(graph.facts[0].method,"llm_source_context")

    def test_candidate_selection_keeps_only_supported_ids(self):
        from tcm_kgqa.context_extraction import CandidateRelationExtractor
        doc,mentions,row=self.example()
        doc.text="patient has symptomA and denies symptomB"
        for m in mentions:m.start=doc.text.index(m.text);m.end=m.start+len(m.text)
        class Chat:
            def complete(self,task,payload):
                if task=="select_relations":return {"selected":[{"id":1,"polarity":"negative","conditions":None}]}
                return {"verdicts":[{"id":0,"verdict":"supported"}]}
        facts,rejected=CandidateRelationExtractor(Chat()).extract(doc,mentions)
        self.assertEqual(len(facts),1)
        self.assertEqual(facts[0].object.name,"symptomB")
        self.assertEqual(facts[0].polarity,"negative")
        self.assertEqual(facts[0].evidence[0].quote,doc.text)
        self.assertEqual(rejected,[])

    def test_uncertain_diagnosis_does_not_become_a_positive_relation(self):
        doc,mentions,row=self.example()
        doc.text="possible DiseaseA?"
        mentions=[Mention("DiseaseA","WMDT",9,17)]
        row.update(subject="DiseaseA",subject_kind="DISEASE",predicate="DISEASE_SYNDROME",
                   object="SyndromeA",object_kind="SYNDROME",evidence_quote=doc.text)
        with self.assertRaisesRegex(ValueError,"uncertain_diagnosis"):
            context_candidate_fact(doc,mentions,row)

    def test_integer_selection_carries_its_predefined_polarity(self):
        from tcm_kgqa.context_extraction import CandidateRelationExtractor
        doc,mentions,row=self.example()
        doc.text="patient has symptomA and denies symptomB"
        for m in mentions:m.start=doc.text.index(m.text);m.end=m.start+len(m.text)
        class Chat:
            def complete(self,task,payload):
                if task=="select_relations":return {"selected":[1]}
                return {"verdicts":[{"id":0,"verdict":"supported"}]}
        facts,rejected=CandidateRelationExtractor(Chat()).extract(doc,mentions)
        self.assertEqual([(f.object.name,f.polarity) for f in facts],[("symptomB","negative")])

    def test_only_one_source_supported_sign_is_presented_per_mention(self):
        from tcm_kgqa.context_extraction import CandidateRelationExtractor
        doc,mentions,row=self.example();captured=[]
        class Chat:
            def complete(self,task,payload):
                captured.extend(payload["candidates"]);return {"selected":[]}
        facts,rejected=CandidateRelationExtractor(Chat()).extract(doc,mentions)
        self.assertEqual([p["polarity"] for p in captured],["positive","positive"])
        self.assertEqual(len({p["mention_id"] for p in captured}),len(captured))
        self.assertEqual(facts,[])

    def test_model_cannot_change_a_selected_propositions_polarity(self):
        from tcm_kgqa.context_extraction import CandidateRelationExtractor
        doc,mentions,row=self.example()
        class Chat:
            def complete(self,task,payload):return {"selected":[{"id":0,"polarity":"negative"}]}
        facts,rejected=CandidateRelationExtractor(Chat()).extract(doc,mentions)
        self.assertEqual(facts,[]);self.assertEqual(rejected[0]["reason"],"polarity_conflicts_with_proposition")

    def test_malformed_verification_rejects_candidates_instead_of_accepting_them(self):
        from tcm_kgqa.context_extraction import CandidateRelationExtractor
        doc,mentions,row=self.example()
        class Chat:
            def complete(self,task,payload):
                if task=="select_relations":return {"selected":[0]}
                return {"verdicts":[{"id":0,"verdict":"unknown_label"}]}
        facts,rejected=CandidateRelationExtractor(Chat()).extract(doc,mentions)
        self.assertEqual(facts,[])
        self.assertEqual(len(rejected),1)
        self.assertTrue(rejected[0]["reason"].startswith("invalid_verification_batch:"))
        self.assertIn("verification_response",rejected[0])

    def test_local_negation_and_trigger_phrases(self):
        from tcm_kgqa.context_extraction import manifestation_polarity
        cases=[("patient denies symptomA","symptomA","negative"),
               ("patient has symptomA","symptomA","positive"),
               ("\u65e0\u660e\u663e\u8bf1\u56e0\u51fa\u73b0\u80f8\u75db","\u80f8\u75db","positive"),
               ("\u65e0\u5934\u6655\u3001\u5934\u75db","\u5934\u75db","negative"),
               ("\u65e0\u5934\u6655\uff0c\u4f46\u80f8\u75db","\u80f8\u75db","positive"),
               ("\u60a3\u8005\u65e0\u529b","\u65e0\u529b","positive"),
               ("\u5076\u6709\u6c57\u51fa","\u5076\u6709\u6c57\u51fa","positive")]
        for text,name,expected in cases:
            start=text.index(name);mention=Mention(name,"TCMSY",start,start+len(name))
            self.assertEqual(manifestation_polarity(text,mention),expected)
