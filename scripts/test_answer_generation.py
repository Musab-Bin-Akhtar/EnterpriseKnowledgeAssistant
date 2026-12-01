
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retrieval_service import RetrievalService
from app.services.answer_generator import AnswerGenerator


def main():
    # Change this question to test different scenarios.
    question = "What is the company's maternity leave policy?"

    vector_store = VectorStore()
    answer_generator = None

    try:
        # STEP 1: Check Qdrant collection
        print("\n========== CHECKING QDRANT ==========")

        if not vector_store.client.collection_exists(
            vector_store.collection_name
        ):
            raise RuntimeError(
                "Qdrant collection does not exist. "
                "Run the vector store test first."
            )

        info = vector_store.client.get_collection(
            vector_store.collection_name
        )

        if not info.points_count:
            raise RuntimeError("Qdrant collection is empty.")

        print(f"Stored points: {info.points_count}")

        # STEP 2: Initialize embedding service
        print("\n========== INITIALIZING EMBEDDINGS ==========")

        embedding_service = EmbeddingService()

        # STEP 3: Initialize retrieval service
        retrieval_service = RetrievalService(
            vector_store=vector_store,
            embedding_service=embedding_service,
        )

        # STEP 4: Display employee question
        print("\n========== EMPLOYEE QUESTION ==========")
        print(question)

        # STEP 5: Retrieve relevant document chunks
        print("\n========== RETRIEVING DOCUMENTS ==========")

        retrieved_chunks = retrieval_service.hybrid_search(
            query=question,
            top_k=5,
            candidate_limit=10,
        )

        print(f"Retrieved chunks: {len(retrieved_chunks)}")

        if not retrieved_chunks:
            print("No relevant documents found.")
            return

        # Display retrieved chunks
        for index, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk["metadata"]

            print(f"\nChunk {index}")
            print(f"Source: {metadata.get('source')}")
            print(f"Page: {metadata.get('page_number')}")
            print(f"Score: {chunk['score']:.4f}")

        # STEP 6: Initialize Gemini
        print("\n========== INITIALIZING GEMINI ==========")

        answer_generator = AnswerGenerator()

        # STEP 7: Generate grounded answer
        print("\n========== GENERATING ANSWER ==========")

        result = answer_generator.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        # STEP 8: Display answer status
        print("\n========== ANSWER STATUS ==========")
        print(result["status"])

        # STEP 9: Display generated answer
        print("\n========== GEMINI ANSWER ==========")
        print(result["answer"])

        # STEP 10: Display only cited sources
        print("\n========== CITED SOURCES ==========")

        if result["sources"]:
            for source in result["sources"]:
                print(
                    f"[{source['reference']}] "
                    f"{source['document']} | "
                    f"Page: {source['page']}"
                )
        else:
            print("No sources cited.")

        # STEP 11: Display retrieval information
        print("\n========== RETRIEVAL INFORMATION ==========")
        print(f"Chunks retrieved: {result['retrieved_count']}")
        print(f"Invalid citations: {result['invalid_citations']}")

        print("\nAnswer generation test completed.")

    finally:
        # Close Gemini client
        if answer_generator is not None:
            answer_generator.close()

        # Close Qdrant local client
        vector_store.close()


if __name__ == "__main__":
    main()
