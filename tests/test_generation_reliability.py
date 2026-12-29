"""Regression tests for docs-only scope, optional rewrite, and concise generation."""
import unittest
from types import SimpleNamespace

from src.generation.scope_guard import QuestionScopeGuard
from src.generation.prompt_builder import build_prompt
from src.retrieval.adaptive_retriever import AdaptiveRetriever
from rag_pipeline import SnowflakeRAG


class ReliabilityTests(unittest.TestCase):
    def test_private_observation_questions_are_blocked(self):
        examples = [
            "How much did our Snowflake warehouse cost last month?",
            "What exact capacity is provisioned for my production instance?",
            "Which warehouse in our account had the highest usage today?",
            "What is the current configuration of my warehouse?",
        ]
        for question in examples:
            with self.subTest(question=question):
                self.assertTrue(QuestionScopeGuard.classify(question)["blocked"])

    def test_documentation_questions_are_not_blocked(self):
        examples = [
            "How can I view the current usage in my Snowflake account?",
            "What is the default warehouse size?",
            "What is the difference between temporary and transient tables in my account?",
            "Which scaling approach helps my dashboard when concurrency increases?",
            "How should I diagnose an error message in my query?",
            "Which SQL command can I use to check current warehouse settings?",
        ]
        for question in examples:
            with self.subTest(question=question):
                self.assertFalse(QuestionScopeGuard.classify(question)["blocked"])

    def test_no_retrieval_or_llm_for_scope_rejection(self):
        rag = SnowflakeRAG.__new__(SnowflakeRAG)
        # Neither model object exists; issuing a retrieval/LLM call would fail.
        response = rag.ask("How much did our Snowflake warehouse cost last month?")
        self.assertEqual(response["status"], "insufficient_context")
        self.assertTrue(response["scope_guard_triggered"])
        self.assertFalse(response["llm_called"])
        self.assertEqual(response["llm_call_count"], 0)
        self.assertEqual(response["context_chunks"], 0)

    def test_disabled_rewrite_preserves_weak_context(self):
        chunk = {"chunk_id": "x", "reranker_score": -2.0}
        class FakeReranker:
            settings = {"candidate_k": 10}
            def retrieve(self, question):
                return {"all_reranked_results": [chunk], "hybrid_results": [chunk]}
        class FakeFilter:
            def filter(self, response):
                return {"next_action": "rewrite_query", "results": [chunk],
                        "relevance_status": "weak", "top_reranker_score": -2.0}
        class FailIfCalled:
            def rewrite(self, question):
                raise AssertionError("Disabled rewrite must not call the model")
        retriever = AdaptiveRetriever(FakeReranker(), FakeFilter(), FailIfCalled(),
                                      enable_query_rewrite=False)
        result = retriever.retrieve("General documentation question")
        self.assertFalse(result["rewrite_attempted"])
        self.assertEqual(result["retry_status"], "disabled")
        self.assertEqual(result["final_action"], "generate")
        self.assertEqual(result["selected_context"], [chunk])

    def test_rewrite_flag_must_be_boolean(self):
        with self.assertRaises(ValueError):
            AdaptiveRetriever(None, None, None, enable_query_rewrite="false")

    def test_concise_prompt_and_explicit_abstention(self):
        prompt = build_prompt("What is a virtual warehouse?",
                              [{"title": "T", "section": "S", "text": "Documentation"}], 40)
        self.assertIn("Use ONE claim by default", prompt)
        self.assertIn('{"status":"insufficient_context","claims":[]}', prompt)
        self.assertIn("hard maximum 40", prompt)
        self.assertIn("ORIGINAL QUESTION:\n\nWhat is a virtual warehouse?", prompt)


if __name__ == "__main__":
    unittest.main()
