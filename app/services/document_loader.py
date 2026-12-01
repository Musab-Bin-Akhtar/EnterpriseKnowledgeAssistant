
from pathlib import Path

import fitz
from docx import Document
from langchain_core.documents import Document as LCDocument


def load_pdf(file_path: str) -> list[LCDocument]:
    """Extract text from a PDF, preserving page-level metadata."""

    documents = []
    path = Path(file_path)

    with fitz.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")

            if text.strip():
                documents.append(
                    LCDocument(
                        page_content=text,
                        metadata={
                            "source": path.name,
                            "file_path": str(path),
                            "file_type": "pdf",
                            "page_number": page_number,
                        },
                    )
                )

    return documents


def load_docx(file_path: str) -> list[LCDocument]:
    """Extract paragraphs and tables from a DOCX file."""

    path = Path(file_path)
    doc = Document(path)

    content = []

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()

        if text:
            content.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells
            )

            if row_text.strip():
                content.append(row_text)

    full_text = "\n".join(content)

    if not full_text.strip():
        return []

    return [
        LCDocument(
            page_content=full_text,
            metadata={
                "source": path.name,
                "file_path": str(path),
                "file_type": "docx",
                "page_number": None,
            },
        )
    ]


def load_document(file_path: str) -> list[LCDocument]:
    """Automatically select the appropriate document loader."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(str(path))

    if extension == ".docx":
        return load_docx(str(path))

    raise ValueError(f"Unsupported file format: {extension}")
