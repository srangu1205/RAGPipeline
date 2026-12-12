"""Retrieve the chunks whose embeddings are closest (cosine similarity) to a user's question."""

import torch
from sentence_transformers import SentenceTransformer, util

from creating_embeedings import MODEL_NAME


def retrieve_matching_chunks(embeddings: torch.Tensor, pages_and_chunks: list[dict],
                             top_k: int = 5, model: SentenceTransformer | None = None,
                             question: str | None = None) -> list[dict]:
    """Ask for a question, embed it, and return the top_k most similar chunks.

    embeddings:       tensor from embeddings_to_tensor(); row i belongs to pages_and_chunks[i].
    model:            pass an already-loaded SentenceTransformer to avoid reloading it.
                      It must be the same model that created the chunk embeddings.
    question:         if None, the user is prompted to type one.
    Returns a list of dicts with score, page_number and sentence_chunk, best match first.
    """
    if question is None:
        question = input("Enter your question: ").strip()
    if model is None:
        model = SentenceTransformer(MODEL_NAME)

    query_embedding = model.encode(question, convert_to_tensor=True).to(embeddings.device)
    scores = util.cos_sim(query_embedding, embeddings)[0]  # one score per chunk
    top_scores, top_indices = torch.topk(scores, k=min(top_k, len(scores)))

    results = []
    print(f"\nQuestion: {question}\n")
    for rank, (score, idx) in enumerate(zip(top_scores.tolist(), top_indices.tolist()), start=1):
        chunk = pages_and_chunks[idx]
        results.append({
            "score": score,
            "page_number": chunk["page_number"],
            "sentence_chunk": chunk["sentence_chunk"],
        })
        print(f"Rank {rank} | Score: {score:.4f} | Page: {chunk['page_number']}")
        print(chunk["sentence_chunk"])
        print("-" * 80)
    return results
