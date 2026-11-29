"""Semantic chunking of pages_and_texts using the all-MiniLM-L6-v2 sentence transformer.

How it works: each page is split into sentences, every sentence is embedded,
and a new chunk starts wherever two neighbouring sentences are not similar
enough (cosine similarity below `similarity_threshold`) - i.e. where the topic
changes - provided the chunk already has `min_chunk_chars` characters. A chunk
is also closed once it would exceed `max_chunk_chars` characters.
"""

import re

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def split_into_sentences(text: str) -> list[str]:
    """Split text on sentence-ending punctuation followed by whitespace."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def chunk_pages_semantic(pages_and_texts: list[dict], similarity_threshold: float = 0.3,
                         min_chunk_chars: int = 300, max_chunk_chars: int = 1000,
                         model_name: str = MODEL_NAME, batch_size: int = 64) -> list[dict]:
    """Split each page into chunks of consecutive, semantically similar sentences.

    similarity_threshold: 0-1. Higher -> more, smaller chunks; lower -> fewer, bigger chunks.
    min_chunk_chars:      a topic change only ends a chunk once it has this many characters
                          (stops headings / captions becoming one-line chunks).
    max_chunk_chars:      hard upper limit on a chunk's length in characters.
    Chunks never cross page boundaries, so every chunk keeps its page number.
    """
    model = SentenceTransformer(model_name)

    # Embed all sentences of all pages in one batched call (much faster than per page).
    page_sentences = [split_into_sentences(page["text"]) for page in pages_and_texts]
    all_sentences = [s for sentences in page_sentences for s in sentences]
    print(f"[INFO] Embedding {len(all_sentences)} sentences with {model_name} ...")
    all_embeddings = model.encode(all_sentences, batch_size=batch_size,
                                  normalize_embeddings=True, show_progress_bar=True)

    chunks = []
    offset = 0
    for page, sentences in zip(pages_and_texts, page_sentences):
        embeddings = all_embeddings[offset:offset + len(sentences)]
        offset += len(sentences)
        if not sentences:
            continue  # empty / image-only page

        # Embeddings are normalised, so the dot product is the cosine similarity.
        similarities = np.sum(embeddings[:-1] * embeddings[1:], axis=1)

        current = [sentences[0]]
        current_sims = []
        for sentence, sim in zip(sentences[1:], similarities):
            current_len = len(" ".join(current))
            too_long = current_len + 1 + len(sentence) > max_chunk_chars
            topic_change = sim < similarity_threshold and current_len >= min_chunk_chars
            if topic_change or too_long:
                chunks.append(_make_chunk(page["page_number"], len(chunks), current, current_sims))
                current, current_sims = [sentence], []
            else:
                current.append(sentence)
                current_sims.append(float(sim))
        chunks.append(_make_chunk(page["page_number"], len(chunks), current, current_sims))

    # Re-number chunk_index per page (it was a running counter above).
    last_page, index = None, 0
    for chunk in chunks:
        index = index + 1 if chunk["page_number"] == last_page else 0
        chunk["chunk_index"], last_page = index, chunk["page_number"]
    return chunks


def _make_chunk(page_number: int, chunk_index: int, sentences: list[str],
                similarities: list[float]) -> dict:
    text = " ".join(sentences)
    return {
        "page_number": page_number,
        "chunk_index": chunk_index,
        "chunk_sentence_count": len(sentences),
        "chunk_char_count": len(text),
        "chunk_word_count": len(text.split()),
        "chunk_token_count": len(text) / 4,  # ~4 characters per token
        # Average similarity between neighbouring sentences inside the chunk.
        "avg_similarity": round(float(np.mean(similarities)), 3) if similarities else None,
        "chunk_text": text,
    }


def display_semantic_chunks(chunks: list[dict], limit: int | None = 10) -> None:
    """Print semantic chunks (first `limit` chunks; pass limit=None to print all)."""
    print(f"Total semantic chunks: {len(chunks)}")
    for chunk in chunks if limit is None else chunks[:limit]:
        print(f"Page number:     {chunk['page_number']}")
        print(f"Chunk index:     {chunk['chunk_index']}")
        print(f"Sentence count:  {chunk['chunk_sentence_count']}")
        print(f"Char count:      {chunk['chunk_char_count']}")
        print(f"Word count:      {chunk['chunk_word_count']}")
        print(f"Token count:     {chunk['chunk_token_count']:.0f}")
        print(f"Avg similarity:  {chunk['avg_similarity']}")
        print(f"Chunk text:      {chunk['chunk_text']}")
        print("-" * 80)
