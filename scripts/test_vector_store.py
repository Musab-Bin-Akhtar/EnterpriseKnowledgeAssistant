
from app.services.ingestion import ingest_directory
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore


def main():

    print("\n========== DOCUMENT INGESTION ==========")

    chunks, failed_files = ingest_directory(
        "data/documents"
    )

    if not chunks:
        print("No documents found.")
        return

    if failed_files:
        raise RuntimeError(
            f"{len(failed_files)} documents failed ingestion."
        )

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    print("\n========== GENERATING EMBEDDINGS ==========")

    embedding_service = EmbeddingService()

    embeddings = embedding_service.embed_documents(
        texts
    )

    print("\n========== INITIALIZING QDRANT ==========")

    vector_store = VectorStore()

    try:
        vector_store.create_collection()

        print("\n========== INSERTING DOCUMENTS ==========")

        vector_store.insert_documents(
            chunks,
            embeddings,
        )

        vector_store.collection_info()

    finally:
        vector_store.close()


if __name__ == "__main__":
    main()
