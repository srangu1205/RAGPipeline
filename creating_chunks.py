"""Split page text into sentences with spaCy."""

from spacy.lang.en import English

# Blank English pipeline + rule-based sentencizer: fast, and no model download needed.
nlp = English()
nlp.add_pipe("sentencizer")


def add_sentences(pages_and_texts: list[dict]) -> list[dict]:
    """Add 'sentences' and 'page_sentence_count' keys to each page dict (in place)."""
    for item in pages_and_texts:
        doc = nlp(item["text"])
        item["sentences"] = [str(sent).strip() for sent in doc.sents if str(sent).strip()]
        item["page_sentence_count"] = len(item["sentences"])
    return pages_and_texts


def add_sentence_chunks(pages_and_texts: list[dict], chunk_size: int = 10) -> list[dict]:
    """Group each page's sentences into chunks of `chunk_size` sentences (in place).

    Adds 'sentence_chunks' (list of lists of sentences) and 'num_chunks' to each item.
    Run add_sentences() first so each item has a 'sentences' key.
    """
    for item in pages_and_texts:
        sentences = item["sentences"]
        item["sentence_chunks"] = [
            sentences[i:i + chunk_size] for i in range(0, len(sentences), chunk_size)
        ]
        item["num_chunks"] = len(item["sentence_chunks"])
    return pages_and_texts


def create_chunk_items(pages_and_texts: list[dict]) -> list[dict]:
    """Flatten every page's sentence chunks into a new list, one dict per chunk.

    Each dict has page_number, sentence_chunk (the chunk's sentences joined into one string),
    chunk_char_count, chunk_word_count and chunk_token_count (~4 characters per token).
    Run add_sentences() and add_sentence_chunks() first.
    """
    pages_and_chunks = []
    for item in pages_and_texts:
        for sentence_chunk in item["sentence_chunks"]:
            joined = " ".join(sentence_chunk).replace("  ", " ").strip()
            pages_and_chunks.append({
                "page_number": item["page_number"],
                "sentence_chunk": joined,
                "chunk_char_count": len(joined),
                "chunk_word_count": len(joined.split()),
                "chunk_token_count": len(joined) / 4,
            })
    return pages_and_chunks


def display_chunk_items(pages_and_chunks: list[dict], limit: int | None = 5) -> None:
    """Print the chunk items from create_chunk_items(); limit=None prints all of them."""
    items = pages_and_chunks if limit is None else pages_and_chunks[:limit]
    print(f"[INFO] Total chunks: {len(pages_and_chunks)} (showing {len(items)})")
    for i, chunk in enumerate(items, start=1):
        print(f"Chunk {i}")
        print(f"Page number:  {chunk['page_number']}")
        print(f"Char count:   {chunk['chunk_char_count']}")
        print(f"Word count:   {chunk['chunk_word_count']}")
        print(f"Token count:  {chunk['chunk_token_count']:.0f}")
        print(f"Text:         {chunk['sentence_chunk']}")
        print("-" * 80)
