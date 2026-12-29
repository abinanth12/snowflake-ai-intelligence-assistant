"""HTTP client tests with a local synthetic server, no model required."""
import json
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from src.frontend.client import APIError, RAGClient


def sample(question, success=True):
    return {
        "request_id": "mock-id", "question": question,
        "status": "success" if success else "insufficient_context",
        "answer": "Example answer. [1]" if success else "Insufficient information.",
        "sources": [{
            "source_id": 1, "chunk_id": "mock", "title": "Example",
            "section": "Example", "url": "https://docs.snowflake.com/en/",
            "excerpt": "Example evidence.", "reranker_score": 3.0
        }] if success else [],
        "citation_ids_valid": True if success else None,
        "metrics": {
            "retrieval_seconds": 0.1, "generation_seconds": 0.2,
            "total_seconds": 0.3, "context_chunks": int(success),
            "retrieved_chunks": int(success), "llm_call_count": int(success),
            "prompt_tokens": 10 if success else 0,
            "generated_tokens": 5 if success else 0,
            "rewrite_attempted": False, "scope_guard_triggered": False
        }
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ready"})
        else:
            self.send_json(404, {})

    def do_POST(self):
        if self.path != "/api/v1/ask":
            self.send_json(404, {})
            return
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        question = data["question"]
        if question == "busy":
            self.send_json(429, {})
        elif question == "invalid":
            self.send_json(502, {})
        elif question == "unavailable":
            self.send_json(503, {})
        elif question == "malformed":
            self.send_json(200, {"unexpected": True})
        elif question == "unknown":
            self.send_json(200, sample(question, False))
        else:
            self.send_json(200, sample(question))


class TestFrontendClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.client = RAGClient(port=cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_health(self):
        self.assertEqual(self.client.health().status, "ready")

    def test_answer_and_sources(self):
        result = self.client.ask("  example  ")
        self.assertEqual(result.question, "example")
        self.assertEqual(result.sources[0].excerpt, "Example evidence.")
        self.assertAlmostEqual(result.metrics.total_seconds, 0.3)

    def test_abstention(self):
        result = self.client.ask("unknown")
        self.assertEqual(result.status, "insufficient_context")
        self.assertEqual(result.sources, [])
        self.assertIsNone(result.citation_ids_valid)

    def test_busy(self):
        with self.assertRaises(APIError) as caught:
            self.client.ask("busy")
        self.assertEqual(caught.exception.status, 429)

    def test_backend_validation_failed(self):
        with self.assertRaises(APIError) as caught:
            self.client.ask("invalid")
        self.assertEqual(caught.exception.status, 502)

    def test_unavailable(self):
        with self.assertRaises(APIError) as caught:
            self.client.ask("unavailable")
        self.assertEqual(caught.exception.status, 503)

    def test_invalid_response(self):
        with self.assertRaisesRegex(APIError, "invalid answer format"):
            self.client.ask("malformed")

    def test_empty_question(self):
        with self.assertRaises(APIError) as caught:
            self.client.ask("  ")
        self.assertEqual(caught.exception.status, 422)


if __name__ == "__main__":
    unittest.main()
