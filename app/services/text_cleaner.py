
import re


def clean_text(text: str) -> str:
    """Normalize extracted text without removing meaningful content."""

    if not text:
        return ""

    # Normalize Windows and Unix line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Normalize horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
