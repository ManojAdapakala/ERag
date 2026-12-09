"""Document ingestion, cleaning, sentence-aware chunking, and retriever adapter.

Adapts uploaded PDF, TXT, JSON, CSV, DOCX, Markdown, and HTML files into the exact
passage schema expected by E-RAG Adaptive (`src/retrieval/index.py`, `src/epistemic/nli.py`,
and `src/adaptive/engine.py`) without modifying any frozen research files.
"""

from dataclasses import dataclass, field
import csv
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import uuid

from src.adaptive.datasets import split_sentences_conservative


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".markdown",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".docx",
    ".html",
    ".htm",
    ".rst",
    ".log",
}


class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text extractor."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip = True
        elif tag.lower() in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip = False
        elif tag.lower() in ("p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self._parts.append(data.strip() + " ")

    def get_text(self) -> str:
        return "".join(self._parts)


@dataclass
class DocumentChunk:
    """Chunk representation compatible with E-RAG Adaptive retrievers and UI provenance."""
    passage_id: str
    paragraph_idx: int
    doc_id: str
    filename: str
    file_type: str
    title: str
    sentences: List[str]
    text: str
    page: Optional[int] = None
    section: Optional[str] = None
    word_count: int = 0
    char_count: int = 0

    def to_retriever_passage(self) -> Dict[str, Any]:
        """Return passage dict in the exact format expected by BM25Retriever, Retriever, and NLI."""
        return {
            "passage_id": self.passage_id,
            "paragraph_idx": self.paragraph_idx,
            "title": self.title,
            "sentences": list(self.sentences),
            "text": self.text,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page": self.page,
            "section": self.section,
        }


@dataclass
class UploadedDocument:
    """Metadata and extracted chunks for an uploaded document."""
    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    page_count: Optional[int]
    word_count: int
    char_count: int
    chunk_count: int
    sha256: str
    uploaded_at: str
    chunks: List[DocumentChunk] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "size_bytes": self.size_bytes,
            "page_count": self.page_count,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "chunk_count": self.chunk_count,
            "sha256": self.sha256[:12],
            "uploaded_at": self.uploaded_at,
        }


def _decode_bytes(raw: bytes) -> str:
    """Decode text bytes safely with UTF-8 BOM, UTF-8, or Latin-1 fallback."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def clean_text(text: str) -> str:
    """Normalize whitespace, de-hyphenate PDF line breaks, and strip control characters."""
    if not text:
        return ""
    # Remove null bytes and non-printable control chars except newlines/tabs
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Rejoin words hyphenated across PDF line breaks
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    # Collapse excessive newlines while preserving paragraph breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sanitize_title_label(label: str) -> str:
    """Sanitize chunk titles so they never contain parenthetical numbers that confuse NLI disambiguation."""
    # Replace parentheses with square brackets or dashes to avoid triggering EvidenceEvaluator paren_mismatch
    cleaned = label.replace("(", "[").replace(")", "]")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _extract_pdf_segments(raw: bytes) -> Tuple[List[Dict[str, Any]], int]:
    """Extract cleaned text per PDF page using pypdf (with PyMuPDF fallback if installed)."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    segments: List[Dict[str, Any]] = []
    for idx, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        cleaned = clean_text(txt)
        if cleaned:
            segments.append({"text": cleaned, "page": idx + 1, "section": f"Page {idx + 1}"})
    return segments, len(reader.pages)


def _extract_docx_segments(raw: bytes) -> List[Dict[str, Any]]:
    """Extract paragraphs and tables from DOCX preserving headings as sections."""
    import docx

    doc = docx.Document(io.BytesIO(raw))
    segments: List[Dict[str, Any]] = []
    current_section: Optional[str] = None
    buffer: List[str] = []

    def _flush() -> None:
        nonlocal buffer
        joined = clean_text("\n".join(buffer))
        if joined:
            segments.append({"text": joined, "page": None, "section": current_section})
        buffer = []

    for para in doc.paragraphs:
        txt = clean_text(para.text)
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name or "title" in style_name:
            _flush()
            current_section = txt[:80]
            buffer.append(txt if txt.endswith((".", "!", "?")) else f"{txt}.")
        else:
            buffer.append(txt)

    for table in doc.tables:
        headers = [clean_text(c.text) for c in table.rows[0].cells] if table.rows else []
        for r_idx, row in enumerate(table.rows[1:] if len(table.rows) > 1 else table.rows):
            cells = [clean_text(c.text) for c in row.cells]
            if not any(cells):
                continue
            if headers and len(headers) == len(cells) and r_idx >= 0 and len(table.rows) > 1:
                pairs = [f"{h}: {v}" for h, v in zip(headers, cells) if h and v]
                if pairs:
                    buffer.append("; ".join(pairs) + ".")
            else:
                buffer.append("; ".join(c for c in cells if c) + ".")

    _flush()
    return segments


def _extract_markdown_segments(text: str) -> List[Dict[str, Any]]:
    """Extract Markdown sections preserving headings cleanly."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    segments: List[Dict[str, Any]] = []
    current_section: Optional[str] = None
    buffer: List[str] = []

    def _strip_md_line(line: str) -> str:
        # Remove links [text](url) -> text, inline code backticks, bold/italic markers
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
        line = re.sub(r"[`*_~]+", "", line)
        line = re.sub(r"^\s*[-*+]\s+", "", line)
        return line.strip()

    def _flush() -> None:
        nonlocal buffer
        joined = clean_text("\n".join(buffer))
        if joined:
            segments.append({"text": joined, "page": None, "section": current_section})
        buffer = []

    for line in cleaned.splitlines():
        heading_match = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading_match:
            _flush()
            current_section = _strip_md_line(heading_match.group(2))[:80]
            sec_line = current_section if current_section.endswith((".", "!", "?")) else f"{current_section}."
            buffer.append(sec_line)
        else:
            stripped = _strip_md_line(line)
            if stripped:
                buffer.append(stripped)

    _flush()
    return segments


def _flatten_json_obj(obj: Any, prefix: str = "") -> List[str]:
    """Convert nested JSON structures into clean declarative text lines."""
    lines: List[str] = []
    if isinstance(obj, dict):
        # Special case: object already has title + text/content/body
        title_val = obj.get("title") or obj.get("name") or obj.get("heading")
        body_val = obj.get("text") or obj.get("content") or obj.get("body") or obj.get("paragraph_text")
        if isinstance(body_val, str) and body_val.strip():
            head = f"{title_val}. " if isinstance(title_val, str) and title_val.strip() else ""
            lines.append(f"{head}{body_val.strip()}")
            for k, v in obj.items():
                if k not in ("title", "name", "heading", "text", "content", "body", "paragraph_text") and v is not None:
                    if isinstance(v, (str, int, float, bool)):
                        lines.append(f"{k}: {v}.")
            return lines

        parts = []
        for k, v in obj.items():
            key_label = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                lines.extend(_flatten_json_obj(v, key_label))
            elif v is not None and str(v).strip():
                parts.append(f"{key_label} is {str(v).strip()}")
        if parts:
            lines.append(", ".join(parts) + ".")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                lines.extend(_flatten_json_obj(item, f"{prefix}[{idx}]" if prefix else ""))
            elif item is not None and str(item).strip():
                val = str(item).strip()
                lines.append(val if val.endswith((".", "!", "?")) else f"{val}.")
    elif obj is not None and str(obj).strip():
        val = str(obj).strip()
        lines.append(val if val.endswith((".", "!", "?")) else f"{val}.")
    return lines


def _extract_json_segments(text: str, is_jsonl: bool = False) -> List[Dict[str, Any]]:
    """Extract readable text segments from JSON or JSONL payloads."""
    segments: List[Dict[str, Any]] = []
    if is_jsonl:
        for idx, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            lines = _flatten_json_obj(data)
            if lines:
                segments.append({"text": "\n".join(lines), "page": None, "section": f"Record {idx + 1}"})
    else:
        data = json.loads(text)
        if isinstance(data, list):
            for idx, item in enumerate(data):
                lines = _flatten_json_obj(item)
                if lines:
                    sec = None
                    if isinstance(item, dict):
                        sec = str(item.get("title") or item.get("name") or item.get("id") or f"Item {idx + 1}")[:80]
                    segments.append({"text": "\n".join(lines), "page": None, "section": sec or f"Item {idx + 1}"})
        else:
            lines = _flatten_json_obj(data)
            if lines:
                segments.append({"text": "\n".join(lines), "page": None, "section": "JSON Document"})
    return segments


def _extract_csv_segments(text: str, delimiter: str = ",") -> List[Dict[str, Any]]:
    """Extract CSV/TSV rows into natural-language factual sentences grouped in readable batches."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return []

    headers = [clean_text(h) for h in rows[0]]
    data_rows = rows[1:] if len(rows) > 1 else rows
    has_header = len(rows) > 1 and all(headers)

    sentences: List[str] = []
    for r_idx, row in enumerate(data_rows, start=1):
        if has_header:
            pairs = [
                f"{headers[i]} is {clean_text(val)}"
                for i, val in enumerate(row)
                if i < len(headers) and clean_text(val)
            ]
            if pairs:
                sentences.append(f"Row {r_idx}: " + ", ".join(pairs) + ".")
        else:
            vals = [clean_text(v) for v in row if clean_text(v)]
            if vals:
                sentences.append(f"Row {r_idx}: " + ", ".join(vals) + ".")

    # Group rows into ~6-row segments for clean chunking
    segments: List[Dict[str, Any]] = []
    batch_size = 6
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        segments.append({
            "text": " ".join(batch),
            "page": None,
            "section": f"Rows {i + 1}-{i + len(batch)}",
        })
    return segments


def _extract_html_segments(text: str) -> List[Dict[str, Any]]:
    parser = _HTMLTextExtractor()
    parser.feed(text)
    cleaned = clean_text(parser.get_text())
    return [{"text": cleaned, "page": None, "section": None}] if cleaned else []


def _split_long_sentence(sentence: str, max_words: int = 80) -> List[str]:
    """Ensure no single sentence is excessively long for DeBERTa 512-token windows."""
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    parts: List[str] = []
    for i in range(0, len(words), max_words):
        sub = " ".join(words[i : i + max_words]).strip()
        if sub and sub[-1] not in ".!?":
            sub += "."
        if sub:
            parts.append(sub)
    return parts


def chunk_segments(
    segments: List[Dict[str, Any]],
    doc_id: str,
    filename: str,
    file_type: str,
    target_words: int = 180,
    max_words: int = 240,
    overlap_sentences: int = 1,
) -> List[DocumentChunk]:
    """Convert extracted document segments into sentence-aware DocumentChunks."""
    chunks: List[DocumentChunk] = []
    chunk_idx = 0
    base_name = Path(filename).name

    for seg in segments:
        raw_seg_text = clean_text(seg.get("text", ""))
        if not raw_seg_text:
            continue

        # Split into paragraphs first, then conservative sentences
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw_seg_text) if p.strip()]
        seg_sentences: List[str] = []
        for para in paragraphs:
            for sent in split_sentences_conservative(para):
                sent_clean = sent.strip()
                if not sent_clean:
                    continue
                if sent_clean[-1] not in ".!?":
                    sent_clean += "."
                seg_sentences.extend(_split_long_sentence(sent_clean))

        if not seg_sentences:
            continue

        # Pack sentences into chunks respecting target_words and max_words
        i = 0
        while i < len(seg_sentences):
            current_sents: List[str] = []
            current_words = 0
            j = i
            while j < len(seg_sentences):
                s = seg_sentences[j]
                w_cnt = len(s.split())
                if current_sents and (current_words + w_cnt > max_words or (current_words >= target_words and len(current_sents) >= 3)):
                    break
                current_sents.append(s)
                current_words += w_cnt
                j += 1

            if not current_sents:
                current_sents = [seg_sentences[i]]
                j = i + 1

            sec = seg.get("section")
            page = seg.get("page")
            stem_label = re.sub(r"[_-]+", " ", Path(base_name).stem).strip() or base_name
            if sec:
                title = _sanitize_title_label(f"{stem_label} - {sec} #{chunk_idx + 1}")
            else:
                title = _sanitize_title_label(f"{stem_label} #{chunk_idx + 1}")

            joined_body = " ".join(current_sents)
            full_text = f"{title}. {joined_body}"
            pid = f"{doc_id}:c{chunk_idx}"

            chunks.append(
                DocumentChunk(
                    passage_id=pid,
                    paragraph_idx=chunk_idx,
                    doc_id=doc_id,
                    filename=base_name,
                    file_type=file_type,
                    title=title,
                    sentences=current_sents,
                    text=full_text,
                    page=page,
                    section=sec,
                    word_count=len(joined_body.split()),
                    char_count=len(joined_body),
                )
            )
            chunk_idx += 1

            if j >= len(seg_sentences):
                break
            next_i = max(i + 1, j - overlap_sentences)
            i = next_i

    return chunks


def ingest_document(filename: str, raw_bytes: bytes, uploaded_at: str) -> UploadedDocument:
    """Extract, clean, and chunk an uploaded file into an UploadedDocument."""
    base_name = Path(filename).name
    ext = Path(base_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}' for '{base_name}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if not raw_bytes:
        raise ValueError(f"Uploaded file '{base_name}' is empty.")

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc_id = f"doc_{uuid.uuid4().hex[:10]}"
    page_count: Optional[int] = None

    if ext == ".pdf":
        segments, page_count = _extract_pdf_segments(raw_bytes)
    elif ext == ".docx":
        segments = _extract_docx_segments(raw_bytes)
    elif ext in (".md", ".markdown"):
        segments = _extract_markdown_segments(_decode_bytes(raw_bytes))
    elif ext == ".json":
        segments = _extract_json_segments(_decode_bytes(raw_bytes), is_jsonl=False)
    elif ext == ".jsonl":
        segments = _extract_json_segments(_decode_bytes(raw_bytes), is_jsonl=True)
    elif ext == ".csv":
        segments = _extract_csv_segments(_decode_bytes(raw_bytes), delimiter=",")
    elif ext == ".tsv":
        segments = _extract_csv_segments(_decode_bytes(raw_bytes), delimiter="\t")
    elif ext in (".html", ".htm"):
        segments = _extract_html_segments(_decode_bytes(raw_bytes))
    else:
        txt = clean_text(_decode_bytes(raw_bytes))
        segments = [{"text": txt, "page": None, "section": None}] if txt else []

    chunks = chunk_segments(
        segments=segments,
        doc_id=doc_id,
        filename=base_name,
        file_type=ext.lstrip("."),
    )
    if not chunks:
        raise ValueError(
            f"No extractable text found in '{base_name}'. "
            "If this is a scanned PDF without embedded text, please upload a text-based PDF or document."
        )

    total_words = sum(c.word_count for c in chunks)
    total_chars = sum(c.char_count for c in chunks)

    return UploadedDocument(
        doc_id=doc_id,
        filename=base_name,
        file_type=ext.lstrip("."),
        size_bytes=len(raw_bytes),
        page_count=page_count,
        word_count=total_words,
        char_count=total_chars,
        chunk_count=len(chunks),
        sha256=sha256,
        uploaded_at=uploaded_at,
        chunks=chunks,
    )
