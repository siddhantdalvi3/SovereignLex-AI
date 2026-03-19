"""Lexical scoring utilities for retrieval candidates."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace

from sovereignlex.retrieval.models import RetrievedChunk

_TOKEN_PATTERN = re.compile(r"\b\w+\b", flags=re.UNICODE)
_BM25_K1 = 1.5
_BM25_B = 0.75


def _tokenize(text: str) -> list[str]:
    """Tokenize text into normalized lexical units."""

    return [
        token for token in _TOKEN_PATTERN.findall(text.lower())
        if len(token) > 1
    ]


def apply_lexical_scores(
    query: str,
    chunks: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Attach normalized BM25-style lexical scores to retrieved chunks."""

    if not chunks:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return [replace(chunk, lexical_score=0.0) for chunk in chunks]

    unique_query_tokens = list(dict.fromkeys(query_tokens))

    tokenized_chunks = [_tokenize(chunk.text) for chunk in chunks]
    lengths = [max(len(tokens), 1) for tokens in tokenized_chunks]
    avg_length = max(sum(lengths) / len(lengths), 1.0)

    doc_freq: Counter[str] = Counter()
    for tokens in tokenized_chunks:
        doc_freq.update(set(tokens))

    total_docs = len(tokenized_chunks)
    raw_scores: list[float] = []

    for tokens, doc_length in zip(tokenized_chunks, lengths, strict=True):
        token_counts = Counter(tokens)
        score = 0.0

        for term in unique_query_tokens:
            term_frequency = token_counts.get(term, 0)
            if term_frequency == 0:
                continue

            df = doc_freq.get(term, 0)
            idf = math.log(((total_docs - df + 0.5) / (df + 0.5)) + 1.0)

            numerator = term_frequency * (_BM25_K1 + 1.0)
            denominator = term_frequency + _BM25_K1 * (
                1.0 - _BM25_B + _BM25_B * (doc_length / avg_length))
            score += idf * (numerator / denominator)

        raw_scores.append(score)

    max_raw_score = max(raw_scores) if raw_scores else 0.0
    if max_raw_score <= 0.0:
        normalized_scores = [0.0 for _ in raw_scores]
    else:
        normalized_scores = [score / max_raw_score for score in raw_scores]

    return [
        replace(chunk, lexical_score=lexical_score)
        for chunk, lexical_score in zip(chunks, normalized_scores, strict=True)
    ]


def select_top_lexical(
    chunks: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """Return the highest lexical-scoring chunks from current candidates."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    sorted_chunks = sorted(
        chunks,
        key=lambda chunk: (
            chunk.lexical_score if chunk.lexical_score is not None else -1.0,
            chunk.similarity_score,
        ),
        reverse=True,
    )
    return sorted_chunks[:top_k]
