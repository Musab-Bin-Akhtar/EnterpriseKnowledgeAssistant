
from pathlib import Path

from app.services.document_loader import load_document
from app.services.text_cleaner import clean_text
from app.services.chunker import split_documents


SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


def ingest_file(file_path: str):
    """Extract, clean and chunk a single document."""

    documents = load_document(file_path)

    for document in documents:
        document.page_content = clean_text(document.page_content)

    # Remove empty documents after cleaning
    documents = [
        document for document in documents
        if document.page_content
    ]

    chunks = split_documents(documents)

    return chunks


def ingest_directory(directory_path: str):
    """Process every supported document in a directory."""

    directory = Path(directory_path)

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory does not exist: {directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(directory)

    all_chunks = []
    failed_files = []

    files = sorted(
        file for file in directory.iterdir()
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for file_path in files:
        try:
            chunks = ingest_file(str(file_path))
            all_chunks.extend(chunks)

            print(
                f"[SUCCESS] {file_path.name}: "
                f"{len(chunks)} chunks generated"
            )

        except Exception as error:
            failed_files.append({
                "file": file_path.name,
                "error": str(error),
            })

            print(f"[FAILED] {file_path.name}: {error}")

    return all_chunks, failed_files
