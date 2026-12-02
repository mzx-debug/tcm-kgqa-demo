"""Confirmed aliases are applied; vector similarity produces proposals only."""
from .types import Entity, Fact, norm_text

class AliasNormalizer:
    def __init__(self, aliases=(), variant_map=None, use_opencc=False):
        self.variant_map = variant_map or {}
        self.converter = None
        if use_opencc:
            from opencc import OpenCC
            self.converter = OpenCC('t2s')
        self.mapping = {}
        for row in aliases:
            kind, canonical = row["kind"], self.fold(row["canonical"])
            for name in [row["canonical"], *row.get("aliases", [])]:
                key = (kind, self.fold(name))
                if key in self.mapping and self.mapping[key] != canonical:
                    raise ValueError(f"Conflicting reviewed alias: {key}")
                self.mapping[key] = canonical

    def fold(self, name):
        value = norm_text(name)
        if self.converter:
            value = self.converter.convert(value)
        return "".join(self.variant_map.get(char, char) for char in value)

    def resolve(self, name, kind):
        value = self.fold(name)
        return Entity(self.mapping.get((kind, value), value), kind)

    def fact(self, fact):
        return Fact(self.resolve(fact.subject.name, fact.subject.kind), fact.predicate,
                    self.resolve(fact.object.name, fact.object.kind), fact.evidence,
                    fact.scope, fact.polarity, fact.conditions, fact.method)

def alias_proposals(terms, embedder, top_k=3):
    """No modification of a graph or alias table occurs here."""
    texts = [x["name"] + "\n" + x.get("context", "") for x in terms]
    vectors = embedder.encode(texts)
    proposals = []
    for i, term in enumerate(terms):
        candidates = []
        for j, other in enumerate(terms):
            if i == j or term["kind"] != other["kind"] or term["name"] == other["name"]:
                continue
            score = sum(a*b for a, b in zip(vectors[i], vectors[j]))
            candidates.append({"name": other["name"], "score": score})
        candidates.sort(key=lambda x: -x["score"])
        if candidates:
            proposals.append({"name": term["name"], "kind": term["kind"],
                              "candidates": candidates[:top_k], "review_status": "pending"})
    return proposals
