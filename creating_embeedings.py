"""Create embeddings for each chunk item with a sentence-transformers model."""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def add_embeddings(pages_and_chunks: list[dict], model_name: str = MODEL_NAME,
                   batch_size: int = 32) -> list[dict]:
    """Embed each chunk's 'sentence_chunk' text and store it under 'embedding' (in place).

    Takes the list returned by creating_chunks.create_chunk_items().
    """
    model = SentenceTransformer(model_name)
    texts = [item["sentence_chunk"] for item in pages_and_chunks]
    print(f"[INFO] Embedding {len(texts)} chunks with {model_name} ...")
    # One batched call is much faster than encoding chunk by chunk.
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
    for item, embedding in zip(pages_and_chunks, embeddings):
        item["embedding"] = embedding
    return pages_and_chunks


def display_embeddings(pages_and_chunks: list[dict], limit: int | None = 5,
                       preview_values: int = 5) -> None:
    """Print chunks with their embeddings; limit=None prints all of them.

    Only the first `preview_values` numbers of each embedding are shown, since the
    full vector (384 numbers) would flood the console.
    """
    items = pages_and_chunks if limit is None else pages_and_chunks[:limit]
    print(f"[INFO] Total chunks: {len(pages_and_chunks)} (showing {len(items)})")
    for i, chunk in enumerate(items, start=1):
        embedding = chunk["embedding"]
        preview = ", ".join(f"{v:.4f}" for v in embedding[:preview_values])
        print(f"Chunk {i}")
        print(f"Page number:     {chunk['page_number']}")
        print(f"Text:            {chunk['sentence_chunk']}")
        print(f"Embedding size:  {len(embedding)}")
        print(f"Embedding:       [{preview}, ...]")
        print("-" * 80)


def embeddings_to_tensor(pages_and_chunks: list[dict], device: str | None = None) -> torch.Tensor:
    """Stack every chunk's 'embedding' into one PyTorch tensor of shape (num_chunks, embedding_size).

    Row i is the embedding of pages_and_chunks[i]. device defaults to "cuda" if a GPU is
    available, otherwise "cpu".
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    stacked = np.stack([item["embedding"] for item in pages_and_chunks])
    return torch.tensor(stacked, dtype=torch.float32, device=device)


def display_tensor(embeddings: torch.Tensor, rows: int = 5, preview_values: int = 5) -> None:
    """Print a tensor's shape, dtype and device, then a preview of its first rows.

    Shows the first `rows` rows and the first `preview_values` numbers of each row.
    """
    print(f"[INFO] Shape:   {tuple(embeddings.shape)}")
    print(f"[INFO] Dtype:   {embeddings.dtype}")
    print(f"[INFO] Device:  {embeddings.device}")
    for i, row in enumerate(embeddings[:rows].tolist()):
        preview = ", ".join(f"{v:.4f}" for v in row[:preview_values])
        print(f"Row {i}: [{preview}, ...]")
