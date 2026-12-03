import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tcm_kgqa.types import Document, Entity, Evidence, Fact, merge_facts
from tcm_kgqa.schema import RELATIONS
from tcm_kgqa.data import bio_records, classic_documents, tcm_sd_documents
from tcm_kgqa.normalization import AliasNormalizer, alias_proposals
from tcm_kgqa.embedding import HashEmbedder
from tcm_kgqa.extraction import composition_rules, candidate_fact, RelationExtractor
from tcm_kgqa.ner import FixtureNER
from tcm_kgqa.llm import MockChat, ServiceChat, LocalChat
from tcm_kgqa.graph import MemoryGraph, Neo4jGraph
from tcm_kgqa.pipeline import build_graph, build_index, make_rag
from tcm_kgqa.fixtures import demo_documents, LEXICON
from tcm_kgqa.evaluation import group_qa, evaluate
from tcm_kgqa.providers import local_directory

ROOT = Path(__file__).resolve().parents[1]

def config():
    cfg = json.loads((ROOT/"configs/demo.json").read_text(encoding="utf-8"))
    cfg["aliases_path"] = str(ROOT/"examples/aliases.json")
    return cfg

class CoreTests(unittest.TestCase):
    def test_bio_unicode_and_iob_transition(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"ner.txt"
            p.write_text("甲\tI-TCMP\n乙\tI-TCMP\n \tO\n丙\tI-CMM", encoding="utf-8")
            text, mentions = list(bio_records(p))[0]
            self.assertEqual(text, "甲乙 丙")
            self.assertEqual([(m.text, m.start, m.end, m.label) for m in mentions],
                             [("甲乙", 0, 2, "TCMP"), ("丙", 3, 4, "CMM")])

    def test_adapters_do_not_turn_class_labels_into_ner_gold(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"train.json"
            row = {"description": "症状甲", "detection": "脉象甲",
                   "lcd_name": "病名甲", "norm_syndrome": "证候甲"}
            p.write_text(json.dumps([row]), encoding="utf-8")
            doc = list(tcm_sd_documents(p))[0]
            self.assertNotIn("证候甲", doc.text)
            self.assertIn("证候甲", doc.retrieval_text())
            self.assertEqual(doc.metadata["norm_syndrome"], "证候甲")

    def test_tcm_sd_json_lines_with_json_extension(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"train.json"
            rows = [{"description": "record A", "detection": "pulse A"},
                    {"description": "record B", "detection": "pulse B"}]
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            docs = list(tcm_sd_documents(path))
            self.assertEqual(len(docs), 2)
            self.assertEqual(docs[1].metadata["source_index"], 1)

    def test_tcm_sd_zip_accepts_json_lines_and_arrays(self):
        import zipfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"cases.zip"
            row = {"description": "record", "detection": "pulse"}
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("train.json", json.dumps(row)+"\n"+json.dumps(row)+"\n")
                archive.writestr("dev.json", json.dumps([row]))
            docs = list(tcm_sd_documents(path))
            self.assertEqual(len(docs), 3)
            self.assertEqual([d.metadata["source_file"] for d in docs], ["train.json", "train.json", "dev.json"])

    def test_classic_prose_formula_not_assumed_to_be_herb_array(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"classic.jsonl"
            p.write_text(json.dumps({"id": 1, "book": "虚构书",
                                     "text": "条文甲", "formula": "方剂甲组成：药材乙。"},
                                    ensure_ascii=False)+"\n", encoding="utf-8")
            doc = list(classic_documents(p))[0]
            self.assertIn("方剂甲", doc.text)
            self.assertIsInstance(doc.formula_info, str)

    def test_alias_proposals_do_not_apply_unconfirmed_merges(self):
        normalizer = AliasNormalizer([{"kind": "HERB", "canonical": "药材乙",
                                      "aliases": ["药材乙别名"]}])
        self.assertEqual(normalizer.resolve("药材乙别名", "HERB").name, "药材乙")
        self.assertEqual(normalizer.resolve("药材乙别名", "FORMULA").name, "药材乙别名")
        rows = [{"name": "药材乙", "kind": "HERB"}, {"name": "药材丙", "kind": "HERB"}]
        self.assertEqual(alias_proposals(rows, HashEmbedder())[0]["review_status"], "pending")
        self.assertEqual(normalizer.resolve("药材丙", "HERB").name, "药材丙")

    def test_fact_merge_preserves_context_and_negation(self):
        a, b = Entity("方剂甲", "FORMULA"), Entity("药材乙", "HERB")
        f1 = Fact(a, "FORMULA_CONTAINS", b, [Evidence("a", "甲含乙")], "case1")
        f2 = Fact(a, "FORMULA_CONTAINS", b, [Evidence("b", "甲含乙")], "case1")
        f3 = Fact(a, "FORMULA_CONTAINS", b, [Evidence("c", "甲不含乙")], "case1", "negative")
        f4 = Fact(a, "FORMULA_CONTAINS", b, [Evidence("d", "甲含乙")], "case2")
        result = merge_facts([f1, f2, f3, f4])
        self.assertEqual(len(result), 3)
        self.assertEqual(len(result[0].evidence), 2)

    def test_rules_reject_excluded_ingredients_and_cooccurrence(self):
        ner = FixtureNER(LEXICON)
        doc = Document("x", "方剂甲组成：药材乙，不含药材丙。", "classic")
        self.assertEqual(list(composition_rules(doc, ner.predict(doc.text))), [])
        doc.text = "文中同时谈到方剂甲和药材乙。"
        self.assertEqual(list(composition_rules(doc, ner.predict(doc.text))), [])

    def test_relation_checks_direction_and_original_evidence(self):
        doc = Document("x", "方剂甲用于证候甲。", "classic")
        mentions = FixtureNER(LEXICON).predict(doc.text)
        row = {"subject": "方剂甲", "subject_kind": "FORMULA",
               "predicate": "FORMULA_SYNDROME", "object": "证候甲", "object_kind": "SYNDROME",
               "evidence_quote": doc.text, "polarity": "positive"}
        self.assertEqual(candidate_fact(doc, mentions, row).predicate, "FORMULA_SYNDROME")
        row["predicate"] = "SYNDROME_TREATMENT"
        with self.assertRaises(ValueError):
            candidate_fact(doc, mentions, row)
        row["predicate"] = "FORMULA_SYNDROME"; row["evidence_quote"] = "不存在的引文"
        with self.assertRaises(ValueError):
            candidate_fact(doc, mentions, row)

    def test_failed_verification_is_not_accepted(self):
        doc = demo_documents()[0]
        class RejectingChat(MockChat):
            def complete(self, task, payload):
                if task == "verify":
                    return {"verdict": "insufficient"}
                return super().complete(task, payload)
        facts, rejected = RelationExtractor(RejectingChat()).extract(
            doc, FixtureNER(LEXICON).predict(doc.text))
        self.assertTrue(rejected)
        self.assertTrue(all(f.method != "llm" for f in facts))

    def test_shared_case_does_not_cross_qa_splits(self):
        rows = [{"id": str(i)+t, "task": t, "question": "病例"+str(i), "reference": {}}
                for i in range(10) for t in ("diagnosis", "treatment")]
        splits = group_qa(rows)
        self.assertFalse({r["question"] for r in splits["dev"]} &
                         {r["question"] for r in splits["test"]})
        self.assertEqual(len(splits["dev"]), 4)

    def test_real_backends_require_explicit_enable(self):
        for constructor in (LocalChat, ServiceChat, Neo4jGraph):
            with self.assertRaises(RuntimeError):
                constructor({"allow_model_calls": False, "allow_database_calls": False})
        with self.assertRaises(ValueError):
            local_directory("this-model-is-not-installed")

    def test_kg_mode_has_no_silent_text_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = config()
            graph, _ = build_graph(cfg, demo_documents(), folder)
            build_index(cfg, graph, folder)
            rag, _ = make_rag(cfg, folder)
            self.assertEqual(rag.retriever.retrieve("组成", "kg"), ([], []))

    def test_offline_pipeline_and_citations_without_network(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch("urllib.request.urlopen", side_effect=AssertionError("network forbidden")):
                cfg = config()
                graph, report = build_graph(cfg, demo_documents(), folder)
                self.assertEqual({f.predicate for f in graph.facts}, set(RELATIONS))
                build_index(cfg, graph, folder)
                rag, _ = make_rag(cfg, folder)
                result = rag.answer("与证候甲相关的方剂组成是什么？")
                self.assertEqual(result["status"], "answered")
                self.assertTrue(result["citations"])
                self.assertTrue(set(result["citations"]) <= {x["id"] for x in result["evidence"]})
                class InventingChat(MockChat):
                    def complete(self, task, payload):
                        return {"answer": "伪造", "citations": ["not_a_retrieved_source"]}
                rag.chat = InventingChat()
                with self.assertRaises(ValueError):
                    rag.answer("证候甲")
                self.assertEqual(len(MemoryGraph.load(Path(folder)/"graph.json").facts), report["assertions"])

    def test_reference_answers_not_passed_to_generation(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = config()
            graph, _ = build_graph(cfg, demo_documents(), folder)
            build_index(cfg, graph, folder)
            rag, _ = make_rag(cfg, folder)
            calls = []
            class RecordingChat(MockChat):
                def complete(self, task, payload):
                    calls.append(payload)
                    return super().complete(task, payload)
            rag.chat = RecordingChat()
            rag.answer("证候甲", task="diagnosis")
            raw = json.dumps(calls, ensure_ascii=False)
            self.assertNotIn('"reference"', raw)
            self.assertNotIn("reference_answer", raw)

    def test_structured_evaluation(self):
        qa = [{"id": "a", "task": "treatment", "question": "x",
               "reference": {"治法": "治法甲", "方剂": "方剂甲", "药物组成": "药材乙、药材丙"}}]
        pred = [{"id": "a", "status": "answered", "answer":
                 {"治法": ["治法甲"], "方剂": ["方剂甲"], "药物组成": ["药材乙"]}}]
        scores = evaluate(qa, pred)["treatment"]
        self.assertEqual(scores["方剂_exact"], 1)
        self.assertAlmostEqual(scores["药物组成_f1"], 2/3)


    def test_classic_structured_list_keeps_source_field_text(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"classic.jsonl"
            record = {"id": 1, "text": "某条文", "formula":
                      [{"name": "方剂甲", "ingredients": ["药材乙", "药材丙"]}]}
            p.write_text(json.dumps(record, ensure_ascii=False)+"\n", encoding="utf-8")
            doc = list(classic_documents(p))[0]
            self.assertIn("方剂甲", doc.text)
            from tcm_kgqa.extraction import structured_formula_facts
            self.assertEqual(len(list(structured_formula_facts(doc))), 2)

    def test_relation_metrics_exclude_imported_source_labels(self):
        from tcm_kgqa.evaluation import evaluate_relations
        fact = Fact(Entity("病名甲", "DISEASE"), "DISEASE_SYNDROME",
                    Entity("证候甲", "SYNDROME"), [Evidence("x", "来源字段")],
                    "x", method="source_metadata").to_dict()
        report = evaluate_relations([], [fact])
        self.assertEqual(report["predicted_assertions"], 0)

    def test_memory_graph_accepts_generator(self):
        doc = demo_documents()[0]
        facts, _ = RelationExtractor(MockChat()).extract(doc, FixtureNER(LEXICON).predict(doc.text))
        graph = MemoryGraph([doc], (x for x in facts))
        self.assertEqual(len(graph.facts), len(merge_facts(facts)))

if __name__ == "__main__":
    unittest.main()
