import re
from pathlib import Path

import pymupdf4llm
from docx import Document


def extract_pdf(path: Path) -> str:
    """Extract PDF contents as Markdown text."""
    return pymupdf4llm.to_markdown(str(path))


def extract_docx(path: Path) -> str:
    """Extract paragraphs and table rows from a DOCX file."""
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_text:
                parts.append(" | ".join(row_text))
    return "\n".join(parts)


def clean_text(text: str) -> str:
    """Normalize horizontal spaces and collapse excessive blank lines."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_resume(file_path: str | Path) -> str:
    """Read and clean resume text from a PDF or DOCX file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        raw_text = extract_pdf(path)
    elif ext == ".docx":
        raw_text = extract_docx(path)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Only .pdf and .docx are supported.")

    cleaned = clean_text(raw_text)
    if len(cleaned) < 100:
        raise ValueError("Extracted very little text. If this is a scanned PDF, OCR is needed.")
    return cleaned
