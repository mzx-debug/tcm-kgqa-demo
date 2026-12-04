import math
import re
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from .types import Evidence, stable_id
from .io import write_json, read_json

def tokens(text):
    clean = re.sub(r"\s+", "", text.lower())
    return [clean[i:i+2] for i in range(max(0, len(clean)-1))] + re.findall(r"[a-z0-9]+", clean)

def chunks_for(documents, size=384, overlap=64):
    if size <= overlap or overlap < 0:
        raise ValueError("chunk size must exceed overlap")
    result = []
    for doc in documents:
        text, start = doc.retrieval_text(), 0
        while start < len(text):
            end = min(len(text), start+size)
            if end < len(text):
                cut = max((text.rfind(mark, start+size//2, end) for mark in "。！？；\n"),
                          default=-1)
                if cut >= start:
                    end = cut+1
            body = text[start:end]
            result.append({"id": "chunk_"+stable_id(doc.id, start, end), "doc_id": doc.id,
                           "start": start, "end": end, "text": body, "title": doc.title,
                           "source_kind": doc.source_kind})
            if end == len(text):
                break
            start = max(start+1, end-overlap)
    return result

class TextIndex:
    def __init__(self, chunks, vectors):
        self.chunks, self.vectors = chunks, vectors
        if len(chunks) != len(vectors):
            raise ValueError("Chunk/vector count mismatch")
        self.counts = [Counter(tokens(c["text"])) for c in chunks]
        self.df = Counter(t for row in self.counts for t in row)
        self.average = sum(sum(c.values()) for c in self.counts)/max(1, len(chunks))

    @classmethod
    def build(cls, documents, embedder, size=384, overlap=64):
        chunks = chunks_for(documents, size, overlap)
        return cls(chunks, embedder.encode([c["text"] for c in chunks]))

    def save(self, directory):
        directory = Path(directory)
        dimension = len(self.vectors[0]) if self.vectors else 0
        write_json(directory/"chunks.json", {"chunks": self.chunks, "dimension": dimension})
        data = array("f", (x for row in self.vectors for x in row))
        (directory/"vectors.f32").write_bytes(data.tobytes())

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        data = read_json(directory/"chunks.json")
        flat = array("f"); flat.frombytes((directory/"vectors.f32").read_bytes())
        dim = data["dimension"]
        if len(flat) != dim*len(data["chunks"]):
            raise ValueError("Corrupt vector index")
        vectors = [list(flat[i*dim:(i+1)*dim]) for i in range(len(data["chunks"]))]
        return cls(data["chunks"], vectors)

    def search(self, question, embedder, top_k=8):
        q, scores = Counter(tokens(question)), defaultdict(float)
        n = len(self.chunks)
        sparse = []
        for i, counts in enumerate(self.counts):
            length = sum(counts.values())
            score = 0.0
            for t, weight in q.items():
                if not counts.get(t):
                    continue
                idf = math.log(1+(n-self.df[t]+0.5)/(self.df[t]+0.5))
                tf = counts[t]
                score += weight*idf*tf*2.2/(tf+1.2*(0.25+0.75*length/(self.average or 1)))
            if score > 0:
                sparse.append((score, i))
        sparse.sort(reverse=True)
        dense = []
        if self.vectors:
            vector = embedder.encode([question])[0]
            if len(vector) != len(self.vectors[0]):
                raise ValueError("Query embedder differs from index dimension")
            dense = [(sum(a*b for a, b in zip(row, vector)), i)
                     for i, row in enumerate(self.vectors)]
            dense = sorted((x for x in dense if x[0] > 0), reverse=True)
        for ranking in (sparse[:20], dense[:20]):
            for rank, (_, i) in enumerate(ranking, 1):
                scores[i] += 1/(60+rank)
        return [self.chunks[i] for i, _ in sorted(scores.items(), key=lambda x: -x[1])[:top_k]]

class HybridRetriever:
    def __init__(self, graph, text_index, ner, normalizer, embedder, settings, remote_graph=None):
        self.graph, self.text_index, self.ner = graph, text_index, ner
        self.normalizer, self.embedder, self.settings = normalizer, embedder, settings
        self.remote_graph = remote_graph

    def retrieve(self, question, mode="hybrid"):
        if mode not in ("llm", "text", "kg", "hybrid"):
            raise ValueError("Unknown retrieval mode")
        if mode == "llm":
            return [], []
        limit = self.settings.get("retrieval", {}).get("top_k", 8)
        mentions = self.ner.predict(question)
        names = {self.normalizer.resolve(m.text, m.kind).id for m in mentions}
        # Exact confirmed names also support conventional queries lacking NER spans.
        names |= {e.id for e in self.graph.entities if e.name in question}
        backend = self.remote_graph or self.graph
        facts = backend.related(names, hops=self.settings.get("retrieval", {}).get("hops", 3), limit=80) if mode in ("kg", "hybrid") and names else []
        facts = list(facts)[:self.settings.get("retrieval", {}).get("max_facts", 80)]
        context, seen, used = [], set(), 0
        budget = self.settings.get("retrieval", {}).get("max_context_chars", 5000)
        for fact in facts:
            for evidence in fact.evidence:
                if evidence.id in seen or used+len(evidence.quote) > budget:
                    continue
                doc = self.graph.documents.get(evidence.doc_id)
                if doc is None:
                    continue
                context.append({"id": evidence.id, "doc_id": doc.id, "text": evidence.quote,
                                "title": doc.title, "source_kind": doc.source_kind,
                                "field": evidence.field})
                used += len(evidence.quote); seen.add(evidence.id)
        if mode in ("text", "hybrid"):
            for chunk in self.text_index.search(question, self.embedder, limit):
                proof = Evidence(chunk["doc_id"], chunk["text"], "retrieval_text")
                if proof.id in seen or used+len(proof.quote) > budget:
                    continue
                context.append({"id": proof.id, "doc_id": proof.doc_id, "text": proof.quote,
                                "title": chunk["title"], "source_kind": chunk["source_kind"],
                                "field": proof.field})
                used += len(proof.quote); seen.add(proof.id)
        available = {c["id"] for c in context}
        # Never send a graph assertion whose full supporting evidence was dropped.
        facts = [f for f in facts if all(e.id in available for e in f.evidence)]
        return facts, context
