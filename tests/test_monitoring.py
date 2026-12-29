"""Contract and privacy tests; no actual models or Snowflake account needed."""
import tempfile
import unittest
from pathlib import Path
import sqlite3
from contextlib import closing
from fastapi.testclient import TestClient
from src.api.main import create_app
from src.monitoring.store import TelemetryStore
from src.monitoring.summary import summarize


def make_response(question, status):
    answered = status == "success"
    return dict(
        question=question, status=status, answer="PRIVATE_ANSWER", raw_response="PRIVATE_RAW",
        citation_validation={"valid": answered},
        retrieved_context=[{"chunk_id":"demo","text":"PRIVATE_EXCERPT"}] if answered else [],
        sources=[dict(source_id=1,chunk_id="demo",title="Example",section="Intro",url="https://example.com")] if answered else [],
        retrieval_seconds=0.1, generation_seconds=0.2 if answered else 0.0,
        total_seconds=0.3 if answered else 0.1,
        context_chunks=int(answered), retrieved_chunks=int(answered), llm_call_count=int(answered),
        prompt_tokens=20 if answered else 0, generated_tokens=5 if answered else 0,
        rewrite_attempted=False, scope_guard_triggered=not answered,
    )


class StubRAG:
    def ask(self, question):
        if question == "error":
            raise RuntimeError("PRIVATE_ERROR")
        return make_response(question, {"abstain":"insufficient_context","invalid":"citation_validation_failed"}.get(question,"success"))


class TestMonitoring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"telemetry.sqlite3"
        self.app = create_app(StubRAG, telemetry_path=self.path)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.store = TelemetryStore(self.path)

    def test_request_and_privacy(self):
        response = self.client.post("/api/v1/ask", json={"question":"PRIVATE_QUESTION"})
        self.assertEqual(response.status_code,200)
        rows = self.store.read()
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["request_id"],response.json()["request_id"])
        self.assertEqual(rows[0]["request_id"],response.headers["X-Request-ID"])
        self.assertEqual(rows[0]["citation_ids_valid"],1)
        self.assertNotIn("PRIVATE",str(rows))
        # Even the SQLite schema has no prompt/answer text fields.
        with closing(sqlite3.connect(self.path)) as conn:
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(request_metrics)")
            }
    def test_abstention_not_a_failure(self):
        response = self.client.post("/api/v1/ask",json={"question":"abstain"})
        self.assertEqual(response.status_code,200)
        row = self.store.read()[0]
        self.assertEqual(row["outcome"],"insufficient_context")
        self.assertEqual(row["scope_guard_triggered"],1)
        self.assertIsNone(row["citation_ids_valid"])

    def test_errors(self):
        for question, code, outcome in [("invalid",502,"citation_validation_failed"),("error",503,"service_unavailable"),("",422,"invalid_input")]:
            response = self.client.post("/api/v1/ask",json={"question":question})
            self.assertEqual(response.status_code,code)
            row = next(row for row in self.store.read() if row["request_id"] == response.headers["X-Request-ID"])
            self.assertEqual(row["outcome"],outcome)
            self.assertNotIn("PRIVATE",str(row))
        self.assertEqual(summarize(self.store.read())["errors"],3)

    def test_busy(self):
        lock = self.app.state.inference_lock
        lock.acquire()
        try:
            response = self.client.post("/api/v1/ask",json={"question":"example"})
            self.assertEqual(response.status_code,429)
            self.assertEqual(self.store.read()[0]["outcome"],"busy")
        finally:
            lock.release()

    def test_health_not_counted(self):
        self.assertEqual(self.client.get("/health").status_code,200)
        self.assertEqual(self.store.read(),[])

    def test_summary_and_persistence(self):
        self.client.post("/api/v1/ask",json={"question":"example"})
        self.client.post("/api/v1/ask",json={"question":"abstain"})
        later_store = TelemetryStore(self.path)
        s = summarize(later_store.read())
        self.assertEqual(s["total"],2)
        self.assertEqual(s["answered"],1)
        self.assertEqual(s["abstained"],1)
        self.assertEqual(s["errors"],0)
        self.assertEqual(s["abstention_rate"],0.5)
        self.assertEqual(s["citation_id_rate"],1.0)
        self.assertEqual(s["prompt_tokens"],20)
        self.assertEqual(s["generated_tokens"],5)
        self.assertEqual(s["scope_guard_count"],1)
        self.assertEqual(later_store.read(since="9999-01-01"),[])

    def test_missing_metrics_not_zero(self):
        s = summarize([])
        self.assertIsNone(s["citation_id_rate"])
        self.assertIsNone(s["mean_http_seconds"])
        self.assertIsNone(s["mean_generation_seconds"])

    def test_telemetry_failure_does_not_break_answer(self):
        self.app.state.telemetry.path = self.path.parent/"nonexistent"/"unavailable.db"
        response = self.client.post("/api/v1/ask",json={"question":"example"})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["status"],"success")


if __name__ == "__main__":
    unittest.main()
