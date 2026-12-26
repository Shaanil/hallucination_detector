"""Small document loader boundary for CLI source files."""

from __future__ import annotations

from pathlib import Path


SUPPORTED_TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".html", ".htm"}


def load_document(path: str | Path) -> str:
    """Load text, Markdown, HTML, PDF, or DOCX as plain text.

    PDF and DOCX support are optional dependencies so the offline mock MVP
    remains lightweight.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"File does not exist: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in SUPPORTED_TEXT_SUFFIXES:
        return file_path.read_text(encoding="utf-8")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as error:
            raise ValueError("PDF support requires the optional 'documents' dependencies") from error
        pages = PdfReader(str(file_path)).pages
        return "\n\n".join(page.extract_text() or "" for page in pages)

    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as error:
            raise ValueError("DOCX support requires the optional 'documents' dependencies") from error
        document = Document(str(file_path))
        return "\n\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip())

    raise ValueError(f"Unsupported source type: {suffix or '[no extension]'}")
