from collections import Counter
from pathlib import Path
from dataclasses import asdict
from .types import Document, Fact, stable_id, merge_facts
from .io import read_json, write_json, write_jsonl, read_jsonl
from .ner import ner_provider
from .providers import chat_provider, embedder_provider
from .normalization import AliasNormalizer
from .extraction import RelationExtractor
from .graph import MemoryGraph, Neo4jGraph
from .retrieval import TextIndex, HybridRetriever
from .rag import RAG

def normalizer_from(config):
    rows = read_json(config["aliases_path"]) if config.get("aliases_path") else []
    return AliasNormalizer(rows, config.get("variant_map", {}), config.get("use_opencc", False))

def build_graph(config, documents, output_dir):
    documents = list(documents)
    if not documents:
        raise ValueError("No source documents supplied")
    if config.get("ner", {}).get("backend", "fixture") == "fixture":
        if any(not d.metadata.get("fixture") for d in documents):
            raise ValueError("Fixture NER only accepts fictional fixtures; select a local NER checkpoint")
    ner, chat = ner_provider(config), chat_provider(config)
    normalizer = normalizer_from(config)
    if config.get("extraction", {}).get("source_field_entities", False):
        from .context_extraction import ContextRelationExtractor, CandidateRelationExtractor
        constructor = CandidateRelationExtractor if config.get("extraction", {}).get("strategy") == "candidate" else ContextRelationExtractor
        extractor = constructor(chat, config.get("extraction", {}).get("verification_batch_size", 8))
    else:
        extractor = RelationExtractor(chat, config.get("include_source_metadata", True))
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    accepted, rejected, mentions_out = [], [], []
    for doc in documents:
        cache_key = stable_id("extract-v2-tcm-label-contract", asdict(doc), config)
        cache_path = out/"checkpoints"/(cache_key+".json")
        if config.get("resume", True) and cache_path.exists():
            cached = read_json(cache_path)
        else:
            mentions = ner.predict(doc.text)
            facts, failures = extractor.extract(doc, mentions)
            cached = {"doc_id": doc.id, "mentions": [asdict(m) for m in mentions],
                      "facts": [f.to_dict() for f in facts], "rejected": failures}
            write_json(cache_path, cached)
        accepted.extend(normalizer.fact(Fact.from_dict(x)) for x in cached["facts"])
        rejected.extend(cached["rejected"])
        mentions_out.append({"doc_id": doc.id, "mentions": cached["mentions"]})
    graph = MemoryGraph(documents, merge_facts(accepted))
    graph.save(out/"graph.json")
    write_jsonl(out/"rejected.jsonl", rejected)
    write_jsonl(out/"mentions.jsonl", mentions_out)
    report = {"documents": len(documents), "entities": len(graph.entities),
              "assertions": len(graph.facts),
              "semantic_triples": len({(f.subject.id, f.predicate, f.object.id) for f in graph.facts}),
              "rejected": len(rejected), "methods": dict(Counter(f.method for f in graph.facts)),
              "model_calls_enabled": config.get("allow_model_calls", False),
              "ner_backend": config.get("ner", {}).get("backend", "fixture")}
    write_json(out/"build_report.json", report)
    return graph, report

def build_index(config, graph, output_dir):
    index = TextIndex.build(list(graph.documents.values()), embedder_provider(config),
                            config.get("retrieval", {}).get("chunk_size", 384),
                            config.get("retrieval", {}).get("overlap", 64))
    index.save(Path(output_dir)/"text_index")
    return index

def make_rag(config, output_dir):
    out = Path(output_dir)
    graph, index = MemoryGraph.load(out/"graph.json"), TextIndex.load(out/"text_index")
    remote = Neo4jGraph(config) if config.get("graph_backend", "memory") == "neo4j" else None
    retriever = HybridRetriever(graph, index, ner_provider(config), normalizer_from(config),
                                embedder_provider(config), config, remote)
    return RAG(retriever, chat_provider(config)), remote
