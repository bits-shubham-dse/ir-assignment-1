"""Document loaders for txt, csv, xlsx, docx, pdf, and plain uploads."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd


SUPPORTED_EXTENSIONS = {".txt", ".csv", ".xlsx", ".xls", ".docx", ".pdf", ".md"}


def _read_txt(raw: bytes) -> str:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _read_csv(raw: bytes) -> str:
    df = pd.read_csv(io.BytesIO(raw))
    return "\n".join(
        " ".join(str(v) for v in row if pd.notna(v)) for _, row in df.iterrows()
    )


def _read_excel(raw: bytes) -> str:
    df = pd.read_excel(io.BytesIO(raw))
    return "\n".join(
        " ".join(str(v) for v in row if pd.notna(v)) for _, row in df.iterrows()
    )


def _read_docx(raw: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(raw))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _read_pdf(raw: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    parts: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            parts.append(text)
    return "\n".join(parts)


def extract_text(filename: str, raw: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md"}:
        return _read_txt(raw)
    if ext == ".csv":
        return _read_csv(raw)
    if ext in {".xlsx", ".xls"}:
        return _read_excel(raw)
    if ext == ".docx":
        return _read_docx(raw)
    if ext == ".pdf":
        return _read_pdf(raw)
    # Fallback: treat as text
    return _read_txt(raw)


def load_documents_from_paths(paths: Iterable[str | Path]) -> Dict[str, str]:
    """Load documents from filesystem paths. Keys are doc_ids (filenames)."""
    docs: Dict[str, str] = {}
    for path in paths:
        p = Path(path)
        if not p.is_file():
            continue
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        raw = p.read_bytes()
        text = extract_text(p.name, raw).strip()
        if text:
            docs[p.name] = text
    return docs


def load_uploaded_files(uploaded_files: List[Any]) -> Dict[str, str]:
    """Load Streamlit UploadedFile objects into {filename: text}."""
    docs: Dict[str, str] = {}
    for uf in uploaded_files:
        name = getattr(uf, "name", "upload.txt")
        raw = uf.read()
        if hasattr(uf, "seek"):
            uf.seek(0)
        text = extract_text(name, raw).strip()
        if text:
            docs[name] = text
    return docs


def summarize_docs(docs: Dict[str, str], preview_chars: int = 200) -> List[Dict[str, Any]]:
    rows = []
    for doc_id, text in docs.items():
        rows.append(
            {
                "doc_id": doc_id,
                "chars": len(text),
                "words": len(text.split()),
                "preview": text[:preview_chars].replace("\n", " ") + ("…" if len(text) > preview_chars else ""),
            }
        )
    return rows
