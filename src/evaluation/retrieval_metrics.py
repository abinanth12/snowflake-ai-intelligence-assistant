"""Metrics for one answerable query. Pure Python; no model or LLM dependency."""
from math import log2

def score_at_k(ranked_chunk_ids, judgments, k=5):
    if k < 1:
        raise ValueError("k must be positive")
    # Keep only the first occurrence of each retrieved chunk.
    ranking = list(dict.fromkeys(ranked_chunk_ids))[:k]
    direct = {cid for cid, grade in judgments.items() if grade == 2}
    if not direct:
        raise ValueError("Retrieval metrics require at least one grade-2 judgment")
    gains = [judgments.get(cid, 0) for cid in ranking]
    hits = sum(cid in direct for cid in ranking)
    first = next((rank for rank, cid in enumerate(ranking, start=1) if cid in direct), None)
    dcg = sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(gains, start=1))
    ideal = sorted(judgments.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(ideal, start=1))
    return {
        "precision": hits / k,
        "recall": hits / len(direct),
        "reciprocal_rank": 1 / first if first is not None else 0.0,
        "hit_rate": float(first is not None),
        "ndcg": dcg / idcg if idcg else 0.0,
    }

if __name__ == "__main__":
    import unittest

    class MetricTests(unittest.TestCase):
        def test_ideal(self):
            result = score_at_k(["a", "b"], {"a": 2, "b": 2}, 2)
            self.assertTrue(all(value == 1.0 for value in result.values()))

        def test_partial_and_misses(self):
            result = score_at_k(["p", "x", "a"], {"a": 2, "b": 2, "p": 1}, 3)
            self.assertAlmostEqual(result["precision"], 1/3)
            self.assertAlmostEqual(result["recall"], 1/2)
            self.assertAlmostEqual(result["reciprocal_rank"], 1/3)
            self.assertEqual(result["hit_rate"], 1.0)
            expected = (1 + 3/log2(4))/(3 + 3/log2(3) + 1/log2(4))
            self.assertAlmostEqual(result["ndcg"], expected)

        def test_no_hit(self):
            result = score_at_k(["x"], {"a": 2}, 5)
            self.assertTrue(all(value == 0.0 for value in result.values()))

        def test_duplicate(self):
            result = score_at_k(["a", "a"], {"a": 2}, 2)
            self.assertEqual(result["precision"], 0.5)
            self.assertEqual(result["recall"], 1.0)

        def test_unanswerable(self):
            with self.assertRaises(ValueError):
                score_at_k(["x"], {}, 5)

    unittest.main()
