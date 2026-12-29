# Offline evaluation

## Dataset and protocol

- Corpus: 6 configured documentation pages, 189 chunks.
- 60 questions in a deterministic category-stratified split: 30 calibration, 30 test; each split contains 20 answerable and 10 unanswerable questions.
- 203 positive question–chunk relevance judgments: 89 direct (grade 2), 114 partial/background (grade 1). Unjudged pairs were treated as 0 for scoring, not proven irrelevant.
- Category distribution over all 60: 15 direct factual, 10 technical keyword, 10 semantic paraphrase, 5 multi-part, 10 in-domain unanswerable, 10 out-of-domain.
- Questions, reference answers and relevance judgments were constructed with assistant assistance before testing; they are provisional and not independently annotated. The corpus snapshot is checksum-bound.
- The calibration split was used for retrieval comparisons, threshold selection, and generation/rewrite experiments. The test split was evaluated after the final recorded configuration and tracked pipeline code were frozen. The recorded end-to-end hashes, model name and dataset matched final calibration. Dependency and model binary hashes were not verified.

Reference answers describe the supplied documentation snapshot, not necessarily current product behavior. A fresh crawl can invalidate the original corpus checksum. Do not bypass validation.

## Retrieval metrics

Precision, recall, reciprocal rank and hit rate treat grade 2 as binary relevance. nDCG uses graded 0/1/2 relevance. Retrieval results were computed at k=1,3,5 over answerable queries, with initialization excluded from timing. The original retrieval calibration preceded the final reliability config changes, but the recorded retrieval settings and dataset labels match the test retrieval run.

| Method | Calibration R@3 | Test R@3 | Calibration nDCG@3 | Test nDCG@3 |
|---|---:|---:|---:|---:|
| Dense | 0.7533 | 0.5267 | 0.7067 | 0.5726 |
| BM25 | 0.7033 | 0.7142 | 0.7025 | 0.7364 |
| Hybrid | 0.7433 | 0.7058 | 0.7379 | 0.6848 |
| Hybrid + cross-encoder | 0.8117 | 0.8158 | 0.8060 | 0.8161 |

The final test retriever achieved 0.95 Hit@3, meaning 19 of 20 answerable questions had at least one judged directly relevant chunk in the top three.

## Generation metrics and review rubric

Structured success checks the API/pipeline contract, not factual accuracy. Valid citation IDs only establish that the source exists in the supplied context.

Correctness review for answerable questions:

- 2: materially complete and correct, without material error.
- 1: partially correct or contains a material error.
- 0: incorrect, does not address requested content, or abstains incorrectly.

Normalized correctness is the sum of grades divided by twice the number of answerable questions. Fully correct rate counts grade 2 only.

Claim-support review for successful answerable responses:

- S: supported by the cited passage(s).
- P: partial or missing important qualifications.
- U: unsupported by cited evidence.
- C: contradicted by cited evidence or context.

A factually correct answer can cite the wrong passage; a supported statement can still be irrelevant to the question. These are separate measures. Qualitative grading is assistant-assisted, subjective and not independently human-reviewed.

| Metric | Calibration | Test |
|---|---:|---:|
| Fully correct / partial / failed (answerable) | 13 / 5 / 2 | 12 / 3 / 5 |
| Fully correct rate | 65% | 60% |
| Normalized correctness | 77.5% | 67.5% |
| Structured success (answerable) | 20/20 | 19/20 |
| Correct abstention (unanswerable) | 10/10 | 10/10 |
| Successful answers with all claims supported | 14/20 | 9/19 |
| Supported individual claims | 21/31 | 20/31 |
| Mean latency (all 30 requests) | 5.782 s | 6.055 s |
| Mean total latency (requests invoking answer LLM) | 8.600 s (20 requests) | 8.538 s (21 requests) |

## Error analysis

The test review found a false abstention despite directly relevant evidence, a reversed numeric constraint, incomplete answers despite available source facts, a retrieval miss, and incorrect or overly generic source use. The 95% structured-success rate is therefore not 95% accuracy. The local model's factual limitations are material and visible in the final reported results.

## Query rewriting experiment

The optional single-retry mechanism was tested on nine weak calibration questions. Candidate recall for the five answerable weak queries increased from 0.92 to 0.96, but top-three recall did not improve (0.92), and mean rewrite time was approximately 4.06 seconds. In the paired generation review, fully correct answerable responses decreased from 13/20 without rewriting to 11/20 with rewriting. The final configuration disabled rewriting. These results are calibration-only, not held-out comparisons.

## Reproducibility

`benchmark_summary.json` contains only aggregate metrics and the provenance fields from the actual reports. The original detailed local logs include retrieved documentation excerpts and should not be redistributed without permission. The evaluation validator enforces the original metadata and dataset checksums. New document versions require a new corpus and corresponding labels; do not modify checksums to force comparisons.

The 30-question held-out set has already been examined. A future configuration or generator should be evaluated on a new independent held-out set rather than tuned against the reported test questions.
