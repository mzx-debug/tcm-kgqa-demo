from .types import stable_id

class RAG:
    def __init__(self, retriever, chat):
        self.retriever, self.chat = retriever, chat

    def answer(self, question, task="knowledge", mode="hybrid", question_id=None):
        facts, evidence = self.retriever.retrieve(question, mode)
        if mode != "llm" and not evidence:
            return {"id": question_id or stable_id(question), "task": task, "question": question,
                    "answer": {} if task != "knowledge" else "", "explanation": "现有证据不足。",
                    "citations": [], "status": "insufficient_evidence",
                    "retrieved_doc_ids": [], "mode": mode}
        payload = {"question": question, "qa_task": task, "baseline_direct": mode == "llm",
                   "facts": [f.to_dict() for f in facts], "evidence": evidence}
        # The interface intentionally has no reference-answer argument.
        result = self.chat.complete("answer", payload)
        if "answer" not in result or not isinstance(result.get("citations", []), list):
            raise ValueError("Invalid answer response")
        allowed = {e["id"] for e in evidence}
        if not set(result.get("citations", [])) <= allowed:
            raise ValueError("Model invented a citation")
        result.update(id=question_id or stable_id(question), task=task, question=question, mode=mode,
                      retrieved_doc_ids=sorted({e["doc_id"] for e in evidence}),
                      retrieved_facts=[f.to_dict() for f in facts],
                      evidence=evidence)
        return result
