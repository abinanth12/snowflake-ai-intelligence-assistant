"""Local unit tests with mocked models; no real Ollama calls or model loading."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from src.generation.query_rewriter import QueryRewriter
from src.generation.prompt_builder import validate_citations
from src.retrieval.adaptive_retriever import AdaptiveRetriever, merge_candidates
from src.retrieval.relevance_filter import RelevanceFilter
from rag_pipeline import SnowflakeRAG


def chunk(cid, score):
    return {
        "chunk_id": cid, "rank": 1, "hybrid_rank": 1,
        "title": "Test", "section": "Section", "source_url": "https://example.test",
        "text": f"Test documentation {cid}",
        "rrf_score": 0.02, "dense_score": None, "sparse_score": 2.0,
        "reranker_score": score,
    }


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.prompts = []

    def generate(self, prompt, response_schema=None):
        self.prompts.append(prompt)
        return {
            "answer": self.response, "model": "fake",
            "generation_seconds": 0.01, "prompt_tokens": 10, "generated_tokens": 5,
            "tokens_per_second": 10, "completion_reason": "stop",
        }


class FakeReranker:
    def __init__(self, initial_score=-1):
        self.settings = {"candidate_k": 10}
        self.hybrid = self
        self.initial_score = initial_score
        self.retry_queries = []
        self.rerank_queries = []

    def retrieve(self, question, top_k=None):
        if top_k is not None:
            self.retry_queries.append(question)
            return {"results": [chunk("a", self.initial_score), chunk("b", 3.5)]}
        candidate = chunk("a", self.initial_score)
        return {"question": question, "hybrid_results": [candidate], "all_reranked_results": [candidate]}

    def rerank(self, question, candidates):
        self.rerank_queries.append(question)
        ranked = sorted(candidates, key=lambda r: -r["reranker_score"])
        return [dict(c, rank=i) for i, c in enumerate(ranked, 1)]


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        p = Path(self.tmp.name) / "sources.yaml"
        p.write_text(yaml.safe_dump({"relevance": {
            "rejection_threshold": -9.6, "strong_threshold": 1.0,
            "min_chunk_score": -9.6, "max_context_chunks": 3,
        }}), encoding="utf-8")
        self.filter = RelevanceFilter(p)

    def tearDown(self):
        self.tmp.cleanup()

    def adaptive(self, score, answer='{"query":"Snowflake warehouse concurrency"}'):
        model = FakeReranker(score)
        llm = FakeLLM(answer)
        return AdaptiveRetriever(model, self.filter, QueryRewriter(llm)), model, llm

    def test_strong_no_rewrite(self):
        adaptive, model, llm = self.adaptive(3)
        result = adaptive.retrieve("Original question")
        self.assertEqual(result["final_action"], "generate")
        self.assertFalse(result["rewrite_attempted"])
        self.assertEqual(llm.prompts, [])
        self.assertEqual(model.retry_queries, [])

    def test_rejected_no_rewrite(self):
        adaptive, model, llm = self.adaptive(-11)
        result = adaptive.retrieve("Original question")
        self.assertEqual(result["final_action"], "abstain")
        self.assertFalse(result["selected_context"])
        self.assertEqual(llm.prompts, [])
        self.assertEqual(model.retry_queries, [])

    def test_weak_bounded_retry_uses_original_for_scoring(self):
        adaptive, model, llm = self.adaptive(-8.1)
        result = adaptive.retrieve("Original question")
        self.assertEqual(result["retry_status"], "completed")
        self.assertEqual(model.retry_queries, ["Snowflake warehouse concurrency"])
        self.assertEqual(model.rerank_queries, ["Original question"])
        self.assertEqual(len(llm.prompts), 1)
        self.assertEqual(result["new_candidate_count"], 1)
        self.assertEqual([c["chunk_id"] for c in result["selected_context"]], ["b", "a"])

    def test_invalid_rewrite_existing_weak_context_retained(self):
        adaptive, model, llm = self.adaptive(-8.1, "not JSON")
        result = adaptive.retrieve("Original question")
        self.assertEqual(result["retry_status"], "error")
        self.assertEqual(result["final_action"], "generate")
        self.assertEqual(result["final_filter"]["relevance_status"], "weak")
        self.assertEqual(len(result["selected_context"]), 1)
        self.assertEqual(model.retry_queries, [])

    def test_original_numeric_constraint_preserved(self):
        llm = FakeLLM('{"query":"warehouse credit rate"}')
        result = QueryRewriter(llm).rewrite("What about 256 credits?")
        self.assertEqual(result["status"], "error")

    def test_merge_deduplicates(self):
        result = merge_candidates([chunk("a", 1)], [chunk("a", 1), chunk("b", 2)])
        self.assertEqual([c["chunk_id"] for c in result], ["a", "b"])
        self.assertEqual(result[0]["candidate_origin"], "both")

    def test_citation_sparse_only(self):
        v = validate_citations("Supported claim [1]", [chunk("a", 2)])
        self.assertTrue(v["valid"])
        self.assertIsNone(v["sources"][0]["similarity_score"])
        self.assertEqual(v["sources"][0]["reranker_score"], 2)

    def test_pipeline_generation_uses_original_question(self):
        adaptive, _, _ = self.adaptive(-8.1)
        llm = FakeLLM(json.dumps({
            "status": "answered", "claims": [{"text": "Test answer", "source_ids": [1]}],
        }))
        rag = SnowflakeRAG.__new__(SnowflakeRAG)
        rag.adaptive = adaptive
        rag.llm = llm
        rag.rag_settings = {"max_answer_words": 100}
        response = rag.ask("Original question")
        self.assertEqual(response["status"], "success")
        self.assertEqual(response["llm_call_count"], 2)
        self.assertIn("ORIGINAL QUESTION:\n\nOriginal question", llm.prompts[0])
        self.assertEqual(response["sources"][0]["chunk_id"], "b")

    def test_pipeline_insufficient_context(self):
        adaptive, _, _ = self.adaptive(3)
        rag = SnowflakeRAG.__new__(SnowflakeRAG)
        rag.adaptive = adaptive
        rag.llm = FakeLLM('{"status":"insufficient_context","claims":[]}')
        rag.rag_settings = {"max_answer_words": 100}
        response = rag.ask("Original question")
        self.assertEqual(response["status"], "insufficient_context")
        self.assertEqual(response["sources"], [])
        self.assertEqual(response["llm_call_count"], 1)

    def test_pipeline_invalid_source_not_returned(self):
        adaptive, _, _ = self.adaptive(3)
        rag = SnowflakeRAG.__new__(SnowflakeRAG)
        rag.adaptive = adaptive
        rag.llm = FakeLLM('{"status":"answered","claims":[{"text":"unsupported","source_ids":[99]}]}')
        rag.rag_settings = {"max_answer_words": 100}
        response = rag.ask("Original question")
        self.assertEqual(response["status"], "structured_validation_failed")
        self.assertEqual(response["sources"], [])
        self.assertNotIn("unsupported", response["answer"])


if __name__ == "__main__":
    unittest.main()
