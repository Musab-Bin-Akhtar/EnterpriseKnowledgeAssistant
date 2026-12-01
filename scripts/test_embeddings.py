
from app.services.ingestion import ingest_directory
from app.services.embedding_service import EmbeddingService


def main():
    print("\n========== DOCUMENT INGESTION ==========\n")

    chunks, failed_files = ingest_directory(
        "data/documents"
    )

    if not chunks:
        print("No chunks available for embedding.")
        return

    if failed_files:
        print(f"Warning: {len(failed_files)} files failed.")

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    print(f"\nTotal chunks: {len(texts)}")

    print("\n========== INITIALIZING MODELS ==========\n")

    embedding_service = EmbeddingService()

    print("\n========== GENERATING EMBEDDINGS ==========\n")

    results = embedding_service.embed_documents(
        texts
    )

    dense_vectors = results["dense"]
    sparse_vectors = results["sparse"]

    print("\n========== EMBEDDING RESULTS ==========\n")

    print(f"Documents: {len(texts)}")
    print(f"Dense vectors: {len(dense_vectors)}")
    print(f"Sparse vectors: {len(sparse_vectors)}")

    print(
        f"Dense dimensions: "
        f"{len(dense_vectors[0])}"
    )

    print(
        f"First dense vector sample: "
        f"{dense_vectors[0][:10]}"
    )

    print(
        f"First sparse vector indices: "
        f"{sparse_vectors[0].indices[:10]}"
    )

    print(
        f"First sparse vector values: "
        f"{sparse_vectors[0].values[:10]}"
    )

    print("\n========== VALIDATION ==========\n")

    assert len(dense_vectors) == len(texts)
    assert len(sparse_vectors) == len(texts)
    assert len(dense_vectors[0]) == 384

    for vector in dense_vectors:
        assert len(vector) == 384

    for vector in sparse_vectors:
        assert len(vector.indices) == len(vector.values)

    print("Dense embedding validation passed.")
    print("Sparse embedding validation passed.")
    print("All embedding tests passed!")


if __name__ == "__main__":
    main()
