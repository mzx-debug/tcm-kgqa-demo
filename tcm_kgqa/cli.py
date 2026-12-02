import argparse
import copy
import json
import os
from pathlib import Path
from dataclasses import asdict
from .io import read_json, read_jsonl, write_json, write_jsonl
from .types import Document

def config_at(path):
    cfg = read_json(path)
    root = Path(path).resolve().parent.parent
    if cfg.get("aliases_path") and not Path(cfg["aliases_path"]).is_absolute():
        cfg["aliases_path"] = str(root/cfg["aliases_path"])
    return cfg

def main(argv=None):
    parser = argparse.ArgumentParser(description="TCM KGQA demo: no automatic model/data downloads")
    parser.add_argument("--config", default="configs/demo.json")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare-docs")
    p.add_argument("--kind", choices=["tcm-sd", "classics", "ner-source"], required=True)
    p.add_argument("--input", required=True); p.add_argument("--output", required=True)
    p = sub.add_parser("prepare-qa")
    p.add_argument("--diagnosis"); p.add_argument("--treatment"); p.add_argument("--knowledge")
    p.add_argument("--output-dir", required=True)
    p = sub.add_parser("train-ner")
    p.add_argument("--train", required=True); p.add_argument("--dev", required=True)
    p.add_argument("--output-dir", required=True)
    p = sub.add_parser("eval-ner")
    p.add_argument("--input", required=True); p.add_argument("--output", required=True)
    p = sub.add_parser("build-graph")
    p.add_argument("--documents", nargs="+", required=True); p.add_argument("--output-dir", required=True)
    p = sub.add_parser("build-index")
    p.add_argument("--output-dir", required=True)
    p = sub.add_parser("load-neo4j")
    p.add_argument("--output-dir", required=True)
    p = sub.add_parser("propose-aliases")
    p.add_argument("--output-dir", required=True); p.add_argument("--output", required=True)
    p = sub.add_parser("ask")
    p.add_argument("--output-dir", required=True); p.add_argument("--question", required=True)
    p.add_argument("--task", choices=["diagnosis", "treatment", "knowledge"], default="knowledge")
    p.add_argument("--mode", choices=["llm", "text", "kg", "hybrid"], default="hybrid")
    p = sub.add_parser("evaluate")
    p.add_argument("--output-dir", required=True); p.add_argument("--questions", required=True)
    p.add_argument("--modes", nargs="+", default=["llm", "text", "hybrid"])
    p = sub.add_parser("eval-relations")
    p.add_argument("--gold", required=True); p.add_argument("--graph", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--include-source-metadata", action="store_true")
    p = sub.add_parser("audit-overlap")
    p.add_argument("--documents", nargs="+", required=True); p.add_argument("--questions", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("offline-demo")
    p.add_argument("--output-dir", default="outputs/offline_demo")
    args = parser.parse_args(argv)
    cfg = config_at(args.config)
    result = dispatch(args, cfg)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))

def dispatch(args, cfg):
    from . import data, evaluation
    from .pipeline import build_graph, build_index, make_rag
    from .graph import MemoryGraph, Neo4jGraph
    if args.command == "prepare-docs":
        factory = {"tcm-sd": data.tcm_sd_documents, "classics": data.classic_documents,
                   "ner-source": data.bio_documents}[args.kind]
        docs = list(data.deduplicate_documents(factory(args.input)))
        write_jsonl(args.output, docs)
        return {"documents": len(docs), "output": args.output}
    if args.command == "prepare-qa":
        rows = []
        for task in ("diagnosis", "treatment", "knowledge"):
            if getattr(args, task):
                rows.extend(data.qa_records(getattr(args, task), task))
        if not rows:
            raise ValueError("Supply at least one local MTCMB file")
        groups = evaluation.group_qa(rows)
        for split, values in groups.items():
            write_jsonl(Path(args.output_dir)/(split+".jsonl"), values)
        return {s: len(v) for s, v in groups.items()}
    if args.command == "train-ner":
        from .training import train_ner
        return train_ner(cfg, args.train, args.dev, args.output_dir)
    if args.command == "eval-ner":
        from .ner import ner_provider
        model = ner_provider(cfg)
        predicted, actual = set(), set()
        for i, (text, labels) in enumerate(data.bio_records(args.input)):
            actual |= {(i, m.start, m.end, m.label) for m in labels}
            predicted |= {(i, m.start, m.end, m.label) for m in model.predict(text)}
        result = evaluation.prf(predicted, actual)
        write_json(args.output, result)
        return result
    if args.command == "build-graph":
        docs = [Document(**row) for file in args.documents for row in read_jsonl(file)]
        _, report = build_graph(cfg, data.deduplicate_documents(docs), args.output_dir)
        return report
    if args.command == "build-index":
        graph = MemoryGraph.load(Path(args.output_dir)/"graph.json")
        index = build_index(cfg, graph, args.output_dir)
        return {"chunks": len(index.chunks)}
    if args.command == "load-neo4j":
        graph = MemoryGraph.load(Path(args.output_dir)/"graph.json")
        remote = Neo4jGraph(cfg)
        try:
            remote.upload(graph)
        finally:
            remote.close()
        return {"uploaded_assertions": len(graph.facts)}
    if args.command == "propose-aliases":
        from .providers import embedder_provider
        from .normalization import alias_proposals
        graph = MemoryGraph.load(Path(args.output_dir)/"graph.json")
        rows = [{"name": e.name, "kind": e.kind} for e in graph.entities]
        proposals = alias_proposals(rows, embedder_provider(cfg))
        write_json(args.output, proposals)
        return {"pending_proposals": len(proposals), "applied": 0}
    if args.command == "ask":
        rag, remote = make_rag(cfg, args.output_dir)
        try:
            return rag.answer(args.question, args.task, args.mode)
        finally:
            if remote:
                remote.close()
    if args.command == "evaluate":
        questions = list(read_jsonl(args.questions))
        rag, remote = make_rag(cfg, args.output_dir)
        reports = {}
        try:
            for mode in args.modes:
                predictions = []
                for row in questions:
                    try:
                        p = rag.answer(row["question"], row["task"], mode, row["id"])
                    except Exception as exc:
                        p = {"id": row["id"], "status": "error", "answer": "",
                             "error": type(exc).__name__+": "+str(exc)}
                    predictions.append(p)
                folder = Path(args.output_dir)/"evaluation"/mode
                write_jsonl(folder/"predictions.jsonl", predictions)
                reports[mode] = evaluation.evaluate(questions, predictions)
                write_json(folder/"metrics.json", reports[mode])
                evaluation.export_review(questions, predictions, folder/"human_review.csv")
        finally:
            if remote:
                remote.close()
        return reports
    if args.command == "eval-relations":
        graph = MemoryGraph.load(args.graph)
        result = evaluation.evaluate_relations(list(read_jsonl(args.gold)),
                    [f.to_dict() for f in graph.facts], args.include_source_metadata)
        write_json(args.output, result)
        return result
    if args.command == "audit-overlap":
        docs = [Document(**row) for file in args.documents for row in read_jsonl(file)]
        rows = evaluation.overlap_candidates(docs, list(read_jsonl(args.questions)))
        write_json(args.output, rows)
        return {"exact_containment_candidates": len(rows)}
    if args.command == "offline-demo":
        if cfg.get("allow_model_calls") or cfg.get("allow_database_calls"):
            raise ValueError("offline-demo requires disabled model and database calls")
        from .fixtures import demo_documents, demo_questions
        graph, report = build_graph(cfg, demo_documents(), args.output_dir)
        build_index(cfg, graph, args.output_dir)
        questions = demo_questions()
        write_jsonl(Path(args.output_dir)/"fictional_questions.jsonl", questions)
        rag, _ = make_rag(cfg, args.output_dir)
        answers = [rag.answer(q["question"], q["task"], "hybrid", q["id"]) for q in questions]
        write_jsonl(Path(args.output_dir)/"fictional_predictions.jsonl", answers)
        return {"build": report, "fictional_metrics": evaluation.evaluate(questions, answers),
                "notice": "Fictional fixtures only. No real model, data download, or Neo4j connection."}
    raise ValueError("Unknown command")
