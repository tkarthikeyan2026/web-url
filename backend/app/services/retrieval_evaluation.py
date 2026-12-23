from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any


Retriever = Callable[[str], Sequence[Mapping[str, Any]]]


def evaluate_retrieval(
    cases: Iterable[Mapping[str, Any]],
    retriever: Retriever,
    *,
    k: int = 5,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("Evaluation k must be at least one.")

    recalls: list[float] = []
    precisions: list[float] = []
    reciprocal_ranks: list[float] = []
    attributed_results = 0
    correctly_attributed_results = 0
    unrelated_count = 0
    unrelated_false_positives = 0
    total_queries = 0

    for case in cases:
        question = case.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Every evaluation case must have a question.")
        results = list(retriever(question))[:k]
        total_queries += 1

        relevant_ids_value = case.get("relevant_chunk_ids")
        relevant_ids = set(relevant_ids_value) if relevant_ids_value is not None else None
        if relevant_ids:
            retrieved_ids = [result.get("chunk_id") for result in results]
            relevant_hits = [chunk_id for chunk_id in retrieved_ids if chunk_id in relevant_ids]
            recalls.append(len(set(relevant_hits)) / len(relevant_ids))
            precisions.append(len(relevant_hits) / k)
            reciprocal_ranks.append(
                next(
                    (
                        1.0 / rank
                        for rank, chunk_id in enumerate(retrieved_ids, start=1)
                        if chunk_id in relevant_ids
                    ),
                    0.0,
                )
            )

            expected_sources_value = case.get("expected_source_urls")
            if expected_sources_value is not None:
                expected_sources = set(expected_sources_value)
                for result in results:
                    if result.get("chunk_id") in relevant_ids:
                        attributed_results += 1
                        if result.get("page_url") in expected_sources:
                            correctly_attributed_results += 1

        if case.get("expects_no_results") is True:
            unrelated_count += 1
            if results:
                unrelated_false_positives += 1

    return {
        "k": k,
        "total_queries": total_queries,
        "relevance_labeled_queries": len(recalls),
        "recall_at_k": sum(recalls) / len(recalls) if recalls else None,
        "precision_at_k": sum(precisions) / len(precisions) if precisions else None,
        "mean_reciprocal_rank": (
            sum(reciprocal_ranks) / len(reciprocal_ranks)
            if reciprocal_ranks
            else None
        ),
        "source_attribution_correctness": (
            correctly_attributed_results / attributed_results
            if attributed_results
            else None
        ),
        "unrelated_questions": unrelated_count,
        "unrelated_false_positive_rate": (
            unrelated_false_positives / unrelated_count if unrelated_count else None
        ),
    }
