
from app.services.vector_store import VectorStore


def main():
    vector_store = None

    try:
        vector_store = VectorStore()

        records, _ = vector_store.client.scroll(
            collection_name=vector_store.collection_name,
            limit=100,
            with_payload=True,
            with_vectors=False,
        )

        print("\n========== ALL STORED CHUNKS ==========")

        for record in records:
            payload = record.payload or {}

            print("\n" + "=" * 65)
            print(f"Document: {payload.get('source')}")
            print(f"Page: {payload.get('page_number')}")
            print(f"Chunk ID: {payload.get('chunk_id')}")
            print(f"Chunk Size: {payload.get('chunk_size')}")
            print("-" * 65)
            print(payload.get("text", ""))

        print(f"\nTotal chunks displayed: {len(records)}")

    finally:
        if vector_store is not None:
            vector_store.close()


if __name__ == "__main__":
    main()
