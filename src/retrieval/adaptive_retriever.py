"""Single-retry adaptive retrieval; final cross-encoder scoring uses original intent."""
from time import perf_counter


def merge_candidates(original, rewritten):
    """Union RRF candidate pools by immutable chunk ID, preferring original metadata."""
    merged = {}
    for origin, candidates in (("original", original), ("rewrite", rewritten)):
        for candidate in candidates:
            cid = candidate["chunk_id"]
            if cid in merged:
                if merged[cid]["text"] != candidate["text"]:
                    raise ValueError(f"Text changed for chunk ID {cid}")
                if origin == "rewrite":
                    merged[cid]["candidate_origin"] = "both"
            else:
                merged[cid] = dict(candidate, candidate_origin=origin)
    return list(merged.values())


class AdaptiveRetriever:
    def __init__(self, reranker, relevance_filter, query_rewriter, enable_query_rewrite=True):
        self.reranker = reranker
        self.relevance_filter = relevance_filter
        self.query_rewriter = query_rewriter
        if not isinstance(enable_query_rewrite, bool):
            raise ValueError("enable_query_rewrite must be a boolean")
        self.enable_query_rewrite = enable_query_rewrite

    def retrieve(self, question):
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")
        start = perf_counter()
        retrieval_start = perf_counter()
        initial = self.reranker.retrieve(question)
        retrieval_seconds = perf_counter() - retrieval_start
        initial_filter = self.relevance_filter.filter(initial)
        final_filter = initial_filter
        final_ranking = initial["all_reranked_results"]
        rewrite = None
        rewrite_seconds = 0.0
        retry_candidate_count = 0
        new_candidate_count = 0
        retry_attempted = False
        retry_status = "not_needed"
        retry_error = None
        candidate_k = self.reranker.settings["candidate_k"]

        # Weak retrieval is the only trigger for rewriting. Never rewrite an
        # immediately rejected query, and never rewrite more than once.
        if initial_filter["next_action"] == "rewrite_query" and not self.enable_query_rewrite:
            retry_status = "disabled"

        if initial_filter["next_action"] == "rewrite_query" and self.enable_query_rewrite:
            rewrite_start = perf_counter()
            rewrite = self.query_rewriter.rewrite(question)
            rewrite_seconds = perf_counter() - rewrite_start
            retry_status = rewrite["status"]
            if rewrite["status"] == "rewritten":
                retry_attempted = True
                retry_start = perf_counter()
                try:
                    # Retrieve on the rewrite, but score all evidence using the
                    # ORIGINAL question. Do not compare logits for different queries.
                    retry = self.reranker.hybrid.retrieve(
                        rewrite["query"], top_k=candidate_k
                    )
                    retry_candidates = retry["results"]
                    retry_candidate_count = len(retry_candidates)
                    original_candidates = initial["hybrid_results"]
                    union = merge_candidates(original_candidates, retry_candidates)
                    new_candidate_count = len(union) - len(original_candidates)
                    if new_candidate_count == 0:
                        retry_status = "no_new_candidates"
                    else:
                        proposed_ranking = self.reranker.rerank(question, union)
                        proposed_filter = self.relevance_filter.filter({
                            "question": question, "all_reranked_results": proposed_ranking,
                        })
                        # Preserve the original context if the retry unexpectedly
                        # yields no usable context. Do not discard valid initial evidence.
                        if proposed_filter["results"]:
                            final_ranking = proposed_ranking
                            final_filter = proposed_filter
                            retry_status = "completed"
                        else:
                            retry_status = "no_usable_retry_context"
                except (ValueError, RuntimeError, OSError) as error:
                    retry_status = "retry_error"
                    retry_error = str(error)
                finally:
                    retrieval_seconds += perf_counter() - retry_start

        if not final_filter["results"] or final_filter["next_action"] == "abstain":
            final_action = "abstain"
            routing_reason = "No usable documentation passed the relevance filter."
        elif final_filter["next_action"] == "generate":
            final_action = "generate"
            routing_reason = "Strong relevance; send original question and selected context."
        else:
            # The bounded retry has been attempted or could not produce a valid
            # rewrite. Low scores alone do not establish lack of evidence.
            # A single grounded generation call must decide whether the sources
            # support an answer; no second rewrite or unconditional answer.
            final_action = "generate"
            routing_reason = (
                "Weak context after bounded rewrite; require grounded answer or abstention."
                if self.enable_query_rewrite else
                "Weak context; rewriting disabled. Require grounded answer or abstention."
            )

        return {
            "question": question,
            "initial_filter": initial_filter,
            "final_filter": final_filter,
            "initial_ranking": initial["all_reranked_results"],
            "final_ranking": final_ranking,
            "selected_context": final_filter["results"] if final_action == "generate" else [],
            "initial_candidate_count": len(initial["all_reranked_results"]),
            "retry_candidate_count": retry_candidate_count,
            "new_candidate_count": new_candidate_count,
            "rewrite": rewrite,
            "rewrite_attempted": rewrite is not None,
            "retry_attempted": retry_attempted,
            "retry_status": retry_status,
            "retry_error": retry_error,
            "final_action": final_action,
            "routing_reason": routing_reason,
            "retrieval_seconds": round(retrieval_seconds, 6),
            "rewrite_seconds": round(rewrite_seconds, 6),
            "adaptive_retrieval_seconds": round(perf_counter() - start, 6),
        }
