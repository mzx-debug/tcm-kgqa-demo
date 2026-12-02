"""Semantic edges are first-class; provenance is retained with each assertion."""
import json
import os
from .types import Document, Entity, Fact, merge_facts
from .schema import RELATIONS, valid_relation
from .io import read_json, write_json
from dataclasses import asdict

def check_fact(fact):
    if not valid_relation(fact.predicate, fact.subject.kind, fact.object.kind):
        raise ValueError("Invalid graph schema")
    if not fact.evidence or not fact.scope:
        raise ValueError("Graph facts require evidence and scope")

class MemoryGraph:
    def __init__(self, documents=(), facts=()):
        self.documents = {doc.id: doc for doc in documents}
        facts = list(facts)
        for fact in facts:
            check_fact(fact)
        self.facts = merge_facts(facts)

    @property
    def entities(self):
        values = {}
        for fact in self.facts:
            values[fact.subject.id] = fact.subject
            values[fact.object.id] = fact.object
        return list(values.values())

    def related(self, entity_ids, predicates=None, hops=2, limit=100):
        if not 1 <= hops <= 3:
            raise ValueError("Supported semantic hop count: 1..3")
        predicates = set(predicates or RELATIONS)
        if not predicates <= set(RELATIONS):
            raise ValueError("Unknown relation code")
        frontier, selected, visited = set(entity_ids), {}, set()
        for _ in range(hops):
            next_ids = set()
            for fact in self.facts:
                if fact.predicate not in predicates:
                    continue
                if fact.subject.id in frontier or fact.object.id in frontier:
                    selected[fact.id] = fact
                    next_ids.update((fact.subject.id, fact.object.id))
                    if len(selected) >= limit:
                        return list(selected.values())
            visited |= frontier
            frontier = next_ids - visited
        # Individual assertions are returned; no new medical edge is inferred from a path.
        return list(selected.values())

    def save(self, path):
        write_json(path, {"documents": [asdict(d) for d in self.documents.values()],
                          "facts": [f.to_dict() for f in self.facts]})

    @classmethod
    def load(cls, path):
        raw = read_json(path)
        return cls([Document(**d) for d in raw["documents"]],
                   [Fact.from_dict(f) for f in raw["facts"]])

class Neo4jGraph:
    def __init__(self, settings):
        if not settings.get("allow_database_calls", False):
            raise RuntimeError("Neo4j calls disabled by configuration")
        from neo4j import GraphDatabase
        cfg = settings["neo4j"]
        password = os.environ.get(cfg.get("password_env", "NEO4J_PASSWORD"), "")
        if not password:
            raise ValueError("Set the configured Neo4j password environment variable")
        self.database = cfg.get("database", "neo4j")
        self.driver = GraphDatabase.driver(cfg["uri"], auth=(cfg.get("user", "neo4j"), password))

    def close(self):
        self.driver.close()

    def upload(self, graph):
        self.driver.execute_query("CREATE CONSTRAINT tcm_entity_id IF NOT EXISTS "
                                  "FOR (n:TCMEntity) REQUIRE n.id IS UNIQUE",
                                  database_=self.database)
        self.driver.execute_query("CREATE CONSTRAINT tcm_document_id IF NOT EXISTS "
                                  "FOR (n:TCMDocument) REQUIRE n.id IS UNIQUE",
                                  database_=self.database)
        docs = [{"id": d.id, "title": d.title, "text": d.retrieval_text(),
                 "source_kind": d.source_kind, "metadata_json": json.dumps(d.metadata, ensure_ascii=False)}
                for d in graph.documents.values()]
        for i in range(0, len(docs), 200):
            self.driver.execute_query(
                "UNWIND $rows AS row MERGE (d:TCMDocument {id:row.id}) SET d += row",
                rows=docs[i:i+200], database_=self.database)
        for predicate in RELATIONS:
            rows = []
            for fact in graph.facts:
                if fact.predicate != predicate:
                    continue
                check_fact(fact)
                rows.append({"head_id": fact.subject.id, "head_name": fact.subject.name,
                             "head_kind": fact.subject.kind, "tail_id": fact.object.id,
                             "tail_name": fact.object.name, "tail_kind": fact.object.kind,
                             "assertion_id": fact.id, "payload": json.dumps(fact.to_dict(), ensure_ascii=False),
                             "scope": fact.scope, "polarity": fact.polarity, "conditions": fact.conditions})
            # The only interpolated identifier comes from the fixed whitelist above.
            query = ("UNWIND $rows AS row "
                     "MERGE (h:TCMEntity {id:row.head_id}) SET h.name=row.head_name,h.kind=row.head_kind "
                     "MERGE (t:TCMEntity {id:row.tail_id}) SET t.name=row.tail_name,t.kind=row.tail_kind "
                     f"MERGE (h)-[r:{predicate} {{assertion_id:row.assertion_id}}]->(t) "
                     "SET r.payload=row.payload,r.scope=row.scope,r.polarity=row.polarity,"
                     "r.conditions=row.conditions")
            for i in range(0, len(rows), 200):
                self.driver.execute_query(query, rows=rows[i:i+200], database_=self.database)

    def related(self, entity_ids, predicates=None, hops=2, limit=100):
        if hops not in (1, 2, 3):
            raise ValueError("Invalid hop count")
        codes = list(predicates or RELATIONS)
        if not set(codes) <= set(RELATIONS):
            raise ValueError("Unknown relation code")
        query = (
            "MATCH (s:TCMEntity) WHERE s.id IN $ids "
            f"MATCH p=(s)-[*1..{hops}]-(t:TCMEntity) "
            "WHERE all(edge IN relationships(p) WHERE type(edge) IN $codes) "
            "UNWIND relationships(p) AS rel "
            "WITH DISTINCT rel WHERE rel.payload IS NOT NULL "
            "RETURN rel.payload AS payload LIMIT $limit")
        rows, _, _ = self.driver.execute_query(query, ids=list(entity_ids), codes=codes,
                                               limit=limit, database_=self.database, routing_="r")
        return [Fact.from_dict(json.loads(row["payload"])) for row in rows]
