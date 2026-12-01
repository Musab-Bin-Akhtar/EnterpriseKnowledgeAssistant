
from app.services.ingestion import ingest_directory


def main():
    documents_folder = "data/documents"

    print("\nStarting document ingestion...\n")

    chunks, failed_files = ingest_directory(
        documents_folder
    )

    print("\n========== INGESTION REPORT ==========")

    print(f"Total chunks generated: {len(chunks)}")
    print(f"Failed files: {len(failed_files)}")

    if chunks:
        print("\n========== FIRST CHUNK ==========")

        first_chunk = chunks[0]

        print("\nContent:")
        print(first_chunk.page_content)

        print("\nMetadata:")
        print(first_chunk.metadata)

    if failed_files:
        print("\n========== FAILED FILES ==========")

        for item in failed_files:
            print(item)

    print("\nIngestion testing completed.")


if __name__ == "__main__":
    main()
