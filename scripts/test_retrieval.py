
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retrieval_service import RetrievalService


def display_results(title, results):
    print(f"\n{'=' * 15} {title} {'=' * 15}")

    if not results:
        print("No matching results found.")
        return

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print(f"Score: {result['score']:.4f}")
        print(f"Source: {result['metadata'].get('source')}")
        print(f"Page: {result['metadata'].get('page_number')}")
        print(f"Text:\n{result['text'][:500]}")
        print("-" * 50)


def main():
    vector_store = VectorStore()

    try:
        # Step 1: Check Qdrant collection
        print("\nChecking Qdrant collection...")

        if not vector_store.client.collection_exists(
            vector_store.collection_name
        ):
            raise RuntimeError(
                "Qdrant collection does not exist. "
                "Run scripts.test_vector_store first."
            )

        collection_info = vector_store.client.get_collection(
            vector_store.collection_name
        )

        if not collection_info.points_count:
            raise RuntimeError(
                "Qdrant collection is empty. "
                "Insert documents before testing retrieval."
            )

        print(f"Collection: {vector_store.collection_name}")
        print(f"Stored points: {collection_info.points_count}")

        # Step 2: Initialize embedding service
        print("\nInitializing embedding models...")

        embedding_service = EmbeddingService()

        # Step 3: Initialize retrieval service
        retrieval = RetrievalService(
            vector_store=vector_store,
            embedding_service=embedding_service,
        )

        # Step 4: Define employee question
        question = "How are company documents reviewed and archived?"

        print(f"\nEmployee Question: {question}")

        # Step 5: Dense semantic search
        dense_results = retrieval.search_dense(
            query=question,
            top_k=3,
        )

        display_results(
            "DENSE SEARCH",
            dense_results,
        )

        # Step 6: Sparse keyword search
        sparse_results = retrieval.search_sparse(
            query=question,
            top_k=3,
        )

        display_results(
            "SPARSE SEARCH",
            sparse_results,
        )

        # Step 7: Hybrid search
        hybrid_results = retrieval.hybrid_search(
            query=question,
            top_k=3,
            candidate_limit=10,
        )

        display_results(
            "HYBRID SEARCH",
            hybrid_results,
        )

        # Step 8: Hybrid search with metadata filtering
        filtered_results = retrieval.hybrid_search(
            query=question,
            top_k=3,
            candidate_limit=10,
            metadata_filter={
                "source": "Company SOP.pdf"
            },
        )

        display_results(
            "FILTERED HYBRID SEARCH",
            filtered_results,
        )

        print("\nAll retrieval tests completed.")

    except Exception as error:
        print(f"\nRETRIEVAL TEST FAILED: {error}")
        raise

    finally:
        vector_store.close()


if __name__ == "__main__":
    main()
