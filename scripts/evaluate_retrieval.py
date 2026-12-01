
import json
from pathlib import Path

from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retrieval_service import RetrievalService
from app.services.reranking_service import RerankingService


DATASET_PATH = Path("data/evaluation_dataset.json")

TOP_K = 5
CANDIDATE_LIMIT = 20


def get_unique_sources(chunks):
    """Return unique document sources while preserving ranking order."""

    sources = []

    for chunk in chunks:
        source = chunk.get("metadata", {}).get("source")

        if source and source not in sources:
            sources.append(source)

    return sources[:TOP_K]


def calculate_metrics(ranked_sources, expected_sources):
    """Calculate document-level Precision@K, Recall@K and MRR."""

    expected = set(expected_sources)
    relevant_count = sum(
        1 for source in ranked_sources if source in expected
    )

    precision = (
    relevant_count / min(TOP_K, len(ranked_sources))
    if ranked_sources else 0.0
)

    recall = (
        relevant_count / len(expected)
        if expected else 0.0
    )

    reciprocal_rank = 0.0

    for rank, source in enumerate(ranked_sources, start=1):
        if source in expected:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
    }


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty list.")

    return dataset


def print_results(name, metrics):
    print(f"\n{name}")
    print("-" * 45)
    print(f"Precision@{TOP_K}: {metrics['precision']:.4f}")
    print(f"Recall@{TOP_K}:    {metrics['recall']:.4f}")
    print(f"MRR:               {metrics['mrr']:.4f}")


def main():
    vector_store = None

    try:
        print("\nLoading evaluation dataset...")

        dataset = load_dataset()

        print(f"Evaluation questions: {len(dataset)}")

        print("\nConnecting to Qdrant...")

        vector_store = VectorStore()

        if not vector_store.client.collection_exists(
            vector_store.collection_name
        ):
            raise RuntimeError(
                "Qdrant collection does not exist. "
                "Run document ingestion and indexing first."
            )

        print("Qdrant connected.")

        print("\nLoading embedding model...")

        embedding_service = EmbeddingService()

        retrieval_service = RetrievalService(
            vector_store=vector_store,
            embedding_service=embedding_service,
        )

        print("\nLoading reranking model...")

        reranking_service = RerankingService()

        hybrid_results = []
        reranked_results = []

        
        for item in dataset:
            question_id = item["id"]
            question = item["question"]
            expected_sources = item["expected_sources"]

            if not expected_sources:
                raise ValueError(
                    f"{question_id} has no expected sources."
                )

            print("\n" + "=" * 60)
            print(f"{question_id}: {question}")
            print("=" * 60)

            # Retrieve candidates once using hybrid search
            candidate_chunks = retrieval_service.hybrid_search(
                query=question,
                top_k=CANDIDATE_LIMIT,
                candidate_limit=CANDIDATE_LIMIT,
            )

            # Baseline: first 5 hybrid search results
            hybrid_chunks = candidate_chunks[:TOP_K]

            # Improved pipeline: hybrid search + reranking
            reranked_chunks = reranking_service.rerank(
                query=question,
                retrieved_chunks=candidate_chunks,
                top_k=TOP_K,
            )

            hybrid_sources = get_unique_sources(hybrid_chunks)
            reranked_sources = get_unique_sources(reranked_chunks)

            hybrid_metrics = calculate_metrics(
                hybrid_sources,
                expected_sources,
            )

            reranked_metrics = calculate_metrics(
                reranked_sources,
                expected_sources,
            )

            hybrid_results.append(hybrid_metrics)
            reranked_results.append(reranked_metrics)

            print("\nExpected sources:")
            for source in expected_sources:
                print(f"  - {source}")

            print("\nHybrid search ranking:")
            for rank, source in enumerate(hybrid_sources, start=1):
                print(f"  {rank}. {source}")

            print("\nHybrid + reranking ranking:")
            for rank, source in enumerate(reranked_sources, start=1):
                print(f"  {rank}. {source}")



        # Calculate average metrics across all questions
        def average_metrics(results):
            count = len(results)

            return {
                metric: sum(item[metric] for item in results) / count
                for metric in ("precision", "recall", "mrr")
            }

        hybrid_average = average_metrics(hybrid_results)
        reranked_average = average_metrics(reranked_results)

        print("\n\n" + "=" * 60)
        print("FINAL RETRIEVAL EVALUATION")
        print("=" * 60)

        print_results("HYBRID SEARCH", hybrid_average)
        print_results("HYBRID SEARCH + RERANKING", reranked_average)

        print("\nIMPROVEMENT")
        print("-" * 45)

        for metric in ("precision", "recall", "mrr"):
            difference = (
                reranked_average[metric] - hybrid_average[metric]
            )

            print(f"{metric.upper()}: {difference:+.4f}")

        print("\nEvaluation completed successfully.")

    except Exception as error:
        print(f"\nEvaluation failed: {error}")
        raise

    finally:
        if vector_store is not None:
            vector_store.close()
            print("\nQdrant connection closed.")


if __name__ == "__main__":
    main()
