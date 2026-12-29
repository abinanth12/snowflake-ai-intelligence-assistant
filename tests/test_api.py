"""Contract tests without downloading models, calling Ollama or changing evaluation."""
import unittest
from fastapi.testclient import TestClient
from src.api.main import create_app


def result(question, status="success"):
    success = status == "success"
    return dict(
        question=question, status=status, answer="Grounded demonstration. [1]" if success else "Insufficient information.",
        citation_validation={"valid": success}, raw_response="PRIVATE_DIAGNOSTIC",
        retrieved_context=[{"chunk_id": "mock-chunk", "text": "Mock source."}] if success else [],
        sources=[dict(source_id=1, chunk_id="mock-chunk", title="Example", section="Intro", url="https://example.com", reranker_score=3.0)] if success else [],
        retrieval_seconds=0.1, generation_seconds=0.2, total_seconds=0.3,
        context_chunks=int(success), retrieved_chunks=int(success), llm_call_count=int(success),
        prompt_tokens=20 if success else 0, generated_tokens=5 if success else 0,
        rewrite_attempted=False, scope_guard_triggered=False
    )


class FakeRAG:
    def ask(self, question):
        if question == "fail":
            raise RuntimeError("SECRET_DETAIL")
        if question == "invalid":
            return result(question, "citation_validation_failed")
        if question == "unknown":
            return result(question, "insufficient_context")
        return result(question)


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.app = create_app(FakeRAG)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ready")

    def test_success(self):
        response = self.client.post("/api/v1/ask", json={"question": "  example  "})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["question"], "example")
        self.assertTrue(body["citation_ids_valid"])
        self.assertEqual(body["sources"][0]["excerpt"], "Mock source.")
        self.assertNotIn("raw_response", body)
        self.assertNotIn("retrieved_context", body)

    def test_abstention(self):
        r = self.client.post("/api/v1/ask", json={"question": "unknown"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "insufficient_context")
        self.assertEqual(r.json()["sources"], [])
        self.assertIsNone(r.json()["citation_ids_valid"])

    def test_request_validation(self):
        for payload in ({}, {"question": " "}, {"question": "x"*2001},
                        {"question": 23}, {"question": "x", "extra": "x"}):
            with self.subTest(payload=str(payload)[:60]):
                self.assertEqual(self.client.post("/api/v1/ask", json=payload).status_code, 422)

    def test_pipeline_validation_error(self):
        r = self.client.post("/api/v1/ask", json={"question": "invalid"})
        self.assertEqual(r.status_code, 502)
        self.assertEqual(r.json()["detail"]["status"], "citation_validation_failed")

    def test_dependency_failure_and_lock_released(self):
        r = self.client.post("/api/v1/ask", json={"question": "fail"})
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("SECRET_DETAIL", r.text)
        self.assertEqual(self.client.post("/api/v1/ask", json={"question": "ok"}).status_code, 200)

    def test_busy(self):
        lock = self.app.state.inference_lock
        lock.acquire()
        try:
            r = self.client.post("/api/v1/ask", json={"question": "ok"})
            self.assertEqual(r.status_code, 429)
            self.assertEqual(r.headers["Retry-After"], "2")
            self.assertEqual(self.client.get("/health").status_code, 200)
        finally:
            lock.release()

    def test_factory_only_once(self):
        initial = self.app.state.rag
        for _ in range(2):
            self.assertEqual(self.client.post("/api/v1/ask", json={"question": "ok"}).status_code, 200)
            self.assertIs(self.app.state.rag, initial)


if __name__ == "__main__":
    unittest.main()
