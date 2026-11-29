"""Fixed-size chunking of pages_and_texts."""


def chunk_pages_fixed_size(pages_and_texts: list[dict], chunk_size: int = 500,
                           chunk_overlap: int = 50) -> list[dict]:
    """Split each page's text into fixed-size character chunks.

    chunk_size:    number of characters in each chunk.
    chunk_overlap: number of characters repeated from the end of the previous
                   chunk, so text cut at a boundary still appears whole in one chunk.
    Chunks never cross page boundaries, so every chunk keeps its page number.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    step = chunk_size - chunk_overlap
    chunks = []
    for page in pages_and_texts:
        text = page["text"]
        for chunk_index, start in enumerate(range(0, len(text), step)):
            chunk_text = text[start:start + chunk_size].strip()
            if not chunk_text:
                continue
            chunks.append({
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
                "chunk_char_count": len(chunk_text),
                "chunk_word_count": len(chunk_text.split()),
                "chunk_token_count": len(chunk_text) / 4,  # ~4 characters per token
                "chunk_text": chunk_text,
            })
            if start + chunk_size >= len(text):
                break  # last chunk of this page already covers the end
    return chunks


def display_chunks(chunks: list[dict], limit: int | None = 10) -> None:
    """Print chunks (first `limit` chunks; pass limit=None to print all)."""
    print(f"Total chunks: {len(chunks)}")
    for chunk in chunks if limit is None else chunks[:limit]:
        print(f"Page number:  {chunk['page_number']}")
        print(f"Chunk index:  {chunk['chunk_index']}")
        print(f"Char count:   {chunk['chunk_char_count']}")
        print(f"Word count:   {chunk['chunk_word_count']}")
        print(f"Token count:  {chunk['chunk_token_count']:.0f}")
        print(f"Chunk text:   {chunk['chunk_text']}")
        print("-" * 80)
