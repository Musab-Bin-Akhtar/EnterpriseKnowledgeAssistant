
import json
from pathlib import Path

from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retrieval_service import RetrievalService
from app.services.reranking_service import RerankingService


DATASET_PATH = Path("data/chunk_evaluation_dataset.json")

TOP_K = 5
CANDIDATE_LIMIT = 20


def get_chunk_identity(chunk):
    """Identify a chunk using its source filename and chunk ID."""

    metadata = chunk.get("metadata", {})

    source = metadata.get("source")
    chunk_id = metadata.get("chunk_id")

    if source is None or chunk_id is None:
        raise ValueError(
            "Retrieved chunk is missing source or chunk_id metadata."
        )

    return source, int(chunk_id)


def calculate_metrics(ranked_chunks, expected_chunks):
    """Calculate chunk-level Precision@K, Recall@K and MRR."""

    expected = set(expected_chunks)

    retrieved = [
        get_chunk_identity(chunk)
        for chunk in ranked_chunks
    ]

    relevant_count = sum(
        1 for identity in retrieved
        if identity in expected
    )

    precision = (
        relevant_count / min(TOP_K, len(retrieved))
        if retrieved else 0.0
    )

    recall = (
        relevant_count / len(expected)
        if expected else 0.0
    )

    reciprocal_rank = 0.0

    for rank, identity in enumerate(retrieved, start=1):
        if identity in expected:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "relevant_retrieved": relevant_count,
    }


def load_dataset():
    """Load and validate the chunk evaluation dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            "Evaluation dataset must be a non-empty list."
        )

    for item in dataset:
        required_fields = {"id", "question", "expected_chunks"}

        if not required_fields.issubset(item):
            raise ValueError(
                f"Invalid dataset entry: {item}"
            )

        if not item["expected_chunks"]:
            raise ValueError(
                f"{item['id']} has no expected chunks."
            )

    return dataset


def print_ranking(title, chunks):
    """Print retrieved chunks in ranking order."""

    print(f"\n{title}")

    for rank, chunk in enumerate(chunks, start=1):
        source, chunk_id = get_chunk_identity(chunk)

        score = chunk.get("score")
        rerank_score = chunk.get("rerank_score")

        print(
            f"  {rank}. {source} | "
            f"Chunk ID: {chunk_id} | "
            f"Score: {score}"
            + (
                f" | Rerank Score: {rerank_score:.4f}"
                if rerank_score is not None
                else ""
            )
        )


def print_metrics(name, metrics):
    """Print average evaluation metrics."""

    print(f"\n{name}")
    print("-" * 45)
    print(f"Precision@{TOP_K}: {metrics['precision']:.4f}")
    print(f"Recall@{TOP_K}:    {metrics['recall']:.4f}")
    print(f"MRR:               {metrics['mrr']:.4f}")


def average_metrics(results):
    """Calculate average metrics across all questions."""

    count = len(results)

    return {
        metric: sum(item[metric] for item in results) / count
        for metric in ("precision", "recall", "mrr")
    }


def main():
    vector_store = None

    try:
        print("\nLoading chunk evaluation dataset...")

        dataset = load_dataset()

        print(f"Evaluation questions: {len(dataset)}")

        print("\nConnecting to Qdrant...")

        vector_store = VectorStore()

        if not vector_store.client.collection_exists(
            vector_store.collection_name
        ):
            raise RuntimeError(
                "Qdrant collection does not exist."
            )

        print("Qdrant connected successfully.")

        print("\nLoading embedding models...")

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

            expected_chunks = {
                (
                    chunk["source"],
                    int(chunk["chunk_id"])
                )
                for chunk in item["expected_chunks"]
            }

            print("\n" + "=" * 65)
            print(f"{question_id}: {question}")
            print("=" * 65)

            print("\nExpected relevant chunks:")

            for source, chunk_id in sorted(expected_chunks):
                print(f"  - {source} | Chunk ID: {chunk_id}")

            # Retrieve candidates once.
            candidate_chunks = retrieval_service.hybrid_search(
                query=question,
                top_k=CANDIDATE_LIMIT,
                candidate_limit=CANDIDATE_LIMIT,
            )

            # Baseline: top 5 hybrid search results.
            hybrid_chunks = candidate_chunks[:TOP_K]

            # Improved pipeline: hybrid search + reranking.
            reranked_chunks = reranking_service.rerank(
                query=question,
                retrieved_chunks=candidate_chunks,
                top_k=TOP_K,
            )

            # Calculate baseline metrics.
            hybrid_metrics = calculate_metrics(
                hybrid_chunks,
                expected_chunks,
            )

            # Calculate reranked metrics.
            reranked_metrics = calculate_metrics(
                reranked_chunks,
                expected_chunks,
            )

            hybrid_results.append(hybrid_metrics)
            reranked_results.append(reranked_metrics)

            # Display rankings.
            print_ranking(
                "HYBRID SEARCH RANKING",
                hybrid_chunks,
            )

            print_ranking(
                "HYBRID SEARCH + RERANKING",
                reranked_chunks,
            )

            print("\nQuestion results:")
            print(
                f"Hybrid relevant chunks: "
                f"{hybrid_metrics['relevant_retrieved']}"
            )
            print(
                f"Reranked relevant chunks: "
                f"{reranked_metrics['relevant_retrieved']}"
            )

        # Calculate aggregate results.
        hybrid_average = average_metrics(hybrid_results)
        reranked_average = average_metrics(reranked_results)

        print("\n\n" + "=" * 65)
        print("FINAL CHUNK-LEVEL RETRIEVAL EVALUATION")
        print("=" * 65)

        print_metrics(
            "HYBRID SEARCH",
            hybrid_average,
        )

        print_metrics(
            "HYBRID SEARCH + RERANKING",
            reranked_average,
        )

        print("\nIMPROVEMENT")
        print("-" * 45)

        for metric in ("precision", "recall", "mrr"):
            difference = (
                reranked_average[metric]
                - hybrid_average[metric]
            )

            print(f"{metric.upper()}: {difference:+.4f}")

        print("\nChunk-level evaluation completed successfully.")

    except Exception as error:
        print(f"\nEvaluation failed: {error}")
        raise

    finally:
        if vector_store is not None:
            vector_store.close()
            print("\nQdrant connection closed.")


if __name__ == "__main__":
    main()
