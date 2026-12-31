"""
Three chunking strategies, from naive to structure-aware. Each takes the
full document text and returns a list of chunk strings.

Why chunk size matters here, concretely: the embedding model this lab uses
(multilingual-e5-large, via Pinecone's integrated inference) has a hard
limit of 507 tokens per input. Text beyond that gets truncated by Pinecone
before it's ever embedded -- silently, no error. A chunk_size of ~800
characters keeps every chunk comfortably under that limit for English or
French text (roughly 150-250 tokens), with room to spare.
"""
import re

DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 100


def fixed_size_chunks(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list:
    """The naive baseline: slice the text into fixed-length windows with a
    little overlap between consecutive chunks. Fast and simple, but has no
    idea where a sentence or a section ends -- a chunk can start or end
    mid-word, mid-sentence, even mid-heading.
    """
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if c]


def sentence_chunks(text: str, target_size: int = DEFAULT_CHUNK_SIZE) -> list:
    """Split into sentences first, then pack sentences into chunks up to
    target_size -- never cutting a sentence in half. A simple regex-based
    sentence splitter is good enough for this lab's prose; a real pipeline
    would reach for a proper sentence tokenizer (e.g. from spaCy or NLTK)
    to handle abbreviations, decimals, etc. correctly.
    """
    # Split after a period/question mark/exclamation point followed by
    # whitespace and a capital letter -- a reasonable heuristic, not a
    # perfect sentence boundary detector.
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ü])", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current = []
    current_len = 0
    for sentence in sentences:
        if current_len + len(sentence) > target_size and current:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(sentence)
        current_len += len(sentence) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks

STRATEGIES = {
    "fixed-size": fixed_size_chunks,
    "sentence-based": sentence_chunks,
}
