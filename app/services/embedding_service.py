
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding


class EmbeddingService:
    """Generate dense and sparse embeddings for document text."""

    def __init__(self):
        print("Loading dense embedding model...")

        self.dense_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        print("Loading sparse embedding model...")

        self.sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm25"
        )

        print("Embedding models loaded successfully.")

    def generate_dense_embeddings(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate dense semantic embeddings."""

        embeddings = self.dense_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        return embeddings.tolist()

    def generate_sparse_embeddings(
        self,
        texts: list[str],
    ):
        """Generate sparse keyword embeddings."""

        embeddings = list(
            self.sparse_model.embed(texts)
        )

        return embeddings

    def embed_documents(
        self,
        texts: list[str],
    ) -> dict:
        """Generate both embedding types for documents."""

        dense_vectors = self.generate_dense_embeddings(
            texts
        )

        sparse_vectors = self.generate_sparse_embeddings(
            texts
        )

        return {
            "dense": dense_vectors,
            "sparse": sparse_vectors,
        }
