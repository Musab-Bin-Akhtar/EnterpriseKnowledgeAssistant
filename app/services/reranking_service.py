
from sentence_transformers import CrossEncoder


class RerankingService:
    """Rerank retrieved document chunks using a cross-encoder."""

    def __init__(self):
        print("Loading reranking model...")

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
        )

        print("Reranking model loaded successfully.")

    def rerank(
        self,
        query: str,
        retrieved_chunks: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """Score and sort retrieved chunks by relevance."""

        if not retrieved_chunks:
            return []

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        pairs = [
            (query, chunk["text"])
            for chunk in retrieved_chunks
        ]

        scores = self.model.predict(pairs)

        reranked_chunks = []

        for chunk, score in zip(retrieved_chunks, scores):
            updated_chunk = chunk.copy()
            updated_chunk["rerank_score"] = float(score)
            reranked_chunks.append(updated_chunk)

        reranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return reranked_chunks[:top_k]
