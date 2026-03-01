"""
TEVEL Advanced Chunker
=======================
Semantic and structure-aware chunking strategy that goes beyond naive
fixed-size sliding windows.

Strategies
----------
1. SentenceBoundaryChunker (default)
   Respects sentence boundaries from NLTK punkt or simple regex.
   Produces chunks of approx *target_chars* characters, never splits
   mid-sentence.

2. ParagraphChunker
   Splits on blank lines. Good for structured academic text.

3. SectionChunker
   Detects section headers (ALL CAPS, "Introduction", "Methods", etc.)
   and splits there. Returns section-labeled chunks.

4. FixedOverlapChunker (fallback)
   Classic sliding window — same as the baseline normalization agent.

All chunkers produce ChunkSpan objects with exact character offsets.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator


# ── ChunkSpan ─────────────────────────────────────────────────────────────────

@dataclass
class ChunkSpan:
    """A text span with exact character offsets within the original document."""
    text: str
    start_offset: int
    end_offset: int
    section_label: str = ""    # e.g. "Introduction", "Results"
    sentence_count: int = 0
    word_count: int = 0

    def __post_init__(self):
        self.word_count = len(self.text.split())

    @property
    def char_count(self) -> int:
        return len(self.text)


# ── Base class ────────────────────────────────────────────────────────────────

class BaseChunker(ABC):
    """Abstract base for all TEVEL chunkers."""

    @abstractmethod
    def chunk(self, text: str) -> list[ChunkSpan]:
        ...

    def validate_offsets(self, text: str, spans: list[ChunkSpan]) -> bool:
        """Verify that span offsets are consistent with the original text."""
        for span in spans:
            if text[span.start_offset:span.end_offset] != span.text:
                return False
        return True


# ── Sentence boundary chunker ─────────────────────────────────────────────────

_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"])")


class SentenceBoundaryChunker(BaseChunker):
    """
    Chunks text by accumulating sentences until *target_chars* is reached.
    Always completes the current sentence before splitting.

    Parameters
    ----------
    target_chars : int
        Target chunk size in characters (default: 512).
    overlap_sentences : int
        Number of sentences to back-step for overlap (default: 1).
    """

    def __init__(self, target_chars: int = 512, overlap_sentences: int = 1) -> None:
        self.target_chars = target_chars
        self.overlap_sentences = max(0, overlap_sentences)

    def _split_sentences(self, text: str) -> list[tuple[int, int, str]]:
        """Returns (start, end, sentence_text) tuples."""
        try:
            from nltk.tokenize import sent_tokenize  # type: ignore
            sentences = sent_tokenize(text)
        except (ImportError, LookupError):
            # Fallback: simple regex sentence splitter
            sentences = _SENT_END.split(text)

        result: list[tuple[int, int, str]] = []
        cursor = 0
        for sent in sentences:
            start = text.find(sent, cursor)
            if start == -1:
                start = cursor
            end = start + len(sent)
            result.append((start, end, sent))
            cursor = end
        return result

    def chunk(self, text: str) -> list[ChunkSpan]:
        sentences = self._split_sentences(text)
        spans: list[ChunkSpan] = []
        buf_sents: list[tuple[int, int, str]] = []
        buf_len = 0

        def flush(sents: list[tuple[int, int, str]]) -> ChunkSpan | None:
            if not sents:
                return None
            start = sents[0][0]
            end = sents[-1][1]
            chunk_text = text[start:end]
            return ChunkSpan(
                text=chunk_text,
                start_offset=start,
                end_offset=end,
                sentence_count=len(sents),
            )

        for sent_start, sent_end, sent_text in sentences:
            buf_sents.append((sent_start, sent_end, sent_text))
            buf_len += len(sent_text)

            if buf_len >= self.target_chars:
                span = flush(buf_sents)
                if span:
                    spans.append(span)
                # Overlap: keep last N sentences
                buf_sents = buf_sents[-self.overlap_sentences:] if self.overlap_sentences else []
                buf_len = sum(len(s[2]) for s in buf_sents)

        # Flush remaining
        if buf_sents:
            span = flush(buf_sents)
            if span:
                spans.append(span)

        return spans


# ── Paragraph chunker ─────────────────────────────────────────────────────────

class ParagraphChunker(BaseChunker):
    """Splits on double newlines (paragraph breaks)."""

    def __init__(self, max_chars: int = 1500) -> None:
        self.max_chars = max_chars

    def chunk(self, text: str) -> list[ChunkSpan]:
        paragraphs = re.split(r"\n{2,}", text)
        spans: list[ChunkSpan] = []
        cursor = 0
        for para in paragraphs:
            para = para.strip()
            if not para:
                cursor = text.find(para, cursor) + len(para) if para else cursor
                continue
            start = text.find(para, cursor)
            if start == -1:
                start = cursor
            end = start + len(para)
            # Split large paragraphs further with fixed chunker
            if len(para) > self.max_chars:
                sub = FixedOverlapChunker(size=self.max_chars, overlap=50)
                for sub_span in sub.chunk(para):
                    spans.append(ChunkSpan(
                        text=sub_span.text,
                        start_offset=start + sub_span.start_offset,
                        end_offset=start + sub_span.end_offset,
                    ))
            else:
                spans.append(ChunkSpan(text=para, start_offset=start, end_offset=end))
            cursor = end
        return spans


# ── Section chunker ───────────────────────────────────────────────────────────

_SECTION_HEADER = re.compile(
    r"^(?:ABSTRACT|INTRODUCTION|BACKGROUND|METHODS?|RESULTS?|DISCUSSION|CONCLUSIONS?|"
    r"MATERIALS?\s+AND\s+METHODS?|REFERENCES?|ACKNOWLEDGEMENTS?|SUPPLEMENTARY.*?|"
    r"\d+\.\s+[A-Z][a-z]+.*?)$",
    re.MULTILINE | re.IGNORECASE,
)


class SectionChunker(BaseChunker):
    """
    Detects section headers and splits there.
    Each section becomes (potentially multiple) chunks with a section label.
    Uses SentenceBoundaryChunker internally for sub-chunking.
    """

    def __init__(self, target_chars: int = 800) -> None:
        self._inner = SentenceBoundaryChunker(target_chars=target_chars)

    def chunk(self, text: str) -> list[ChunkSpan]:
        # Find section boundaries
        sections: list[tuple[int, str, str]] = []  # (start, label, section_text)
        last_start = 0
        last_label = "preamble"

        for m in _SECTION_HEADER.finditer(text):
            section_text = text[last_start:m.start()].strip()
            if section_text:
                sections.append((last_start, last_label, section_text))
            last_start = m.start()
            last_label = m.group(0).strip()[:50]

        # Last section
        remaining = text[last_start:].strip()
        if remaining:
            sections.append((last_start, last_label, remaining))

        # Convert sections to spans
        spans: list[ChunkSpan] = []
        for sect_start, label, sect_text in sections:
            for sub in self._inner.chunk(sect_text):
                spans.append(ChunkSpan(
                    text=sub.text,
                    start_offset=sect_start + sub.start_offset,
                    end_offset=sect_start + sub.end_offset,
                    section_label=label,
                    sentence_count=sub.sentence_count,
                ))
        return spans


# ── Fixed-overlap (baseline) ──────────────────────────────────────────────────

class FixedOverlapChunker(BaseChunker):
    """Classic fixed-size sliding window chunker (deterministic baseline)."""

    def __init__(self, size: int = 512, overlap: int = 64) -> None:
        self.size = size
        self.overlap = min(overlap, size // 2)

    def chunk(self, text: str) -> list[ChunkSpan]:
        spans: list[ChunkSpan] = []
        step = max(1, self.size - self.overlap)
        pos = 0
        while pos < len(text):
            end = min(pos + self.size, len(text))
            spans.append(ChunkSpan(
                text=text[pos:end],
                start_offset=pos,
                end_offset=end,
            ))
            if end == len(text):
                break
            pos += step
        return spans


# ── Factory ───────────────────────────────────────────────────────────────────

def get_chunker(strategy: str = "sentence", **kwargs) -> BaseChunker:
    """
    Factory for chunkers.

    Parameters
    ----------
    strategy : "sentence" | "paragraph" | "section" | "fixed"
    **kwargs : passed to the chunker constructor
    """
    strategies = {
        "sentence": SentenceBoundaryChunker,
        "paragraph": ParagraphChunker,
        "section": SectionChunker,
        "fixed": FixedOverlapChunker,
    }
    cls = strategies.get(strategy)
    if cls is None:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}. Choose from: {list(strategies)}")
    return cls(**kwargs)
