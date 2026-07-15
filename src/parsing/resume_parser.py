"""
Extracts raw text from an uploaded PDF or DOCX resume, so it can be fed to
the classifier / recommender / fit_predictor without asking the user to
paste text manually. Used by app/streamlit_app.py.
"""
from pathlib import Path


def parse_pdf(file_path: str | Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def parse_docx(file_path: str | Path) -> str:
    import docx

    doc = docx.Document(str(file_path))
    paragraphs = [p.text for p in doc.paragraphs]
    return "\n".join(paragraphs).strip()


def parse_resume(file_path: str | Path) -> str:
    """Dispatches on file extension. Raises ValueError for unsupported types."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(file_path)
    if suffix == ".docx":
        return parse_docx(file_path)
    if suffix == ".txt":
        return Path(file_path).read_text(errors="ignore").strip()
    raise ValueError(f"Unsupported resume file type: {suffix}")
