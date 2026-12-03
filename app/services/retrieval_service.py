
from qdrant_client import models


class RetrievalService:
    """Retrieve relevant document chunks from Qdrant."""

    def __init__(self, vector_store, embedding_service):
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.client = vector_store.client
        self.collection_name = vector_store.collection_name

    def _build_filter(self, metadata_filter=None):
        """Build a Qdrant filter from metadata conditions.

        An empty list is rejected to prevent accidental unrestricted retrieval.
        """

        if metadata_filter is None:
            return None

        if not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dictionary.")

        if not metadata_filter:
            return None

        conditions = []

        for key, value in metadata_filter.items():

            if isinstance(value, (list, tuple, set)):
                values = list(value)

                if not values:
                    raise ValueError(
                        f"Empty filter values are not allowed for '{key}'."
                    )

                match_condition = models.MatchAny(any=values)

            else:
                if value is None:
                    raise ValueError(
                        f"Filter value cannot be None for '{key}'."
                    )

                match_condition = models.MatchValue(value=value)

            conditions.append(
                models.FieldCondition(
                    key=key,
                    match=match_condition,
                )
            )

        if not conditions:
            raise ValueError(
                "A metadata filter must contain at least one valid condition."
            )

        return models.Filter(must=conditions)

    def _format_results(self, points):
        """Convert Qdrant results into readable dictionaries."""

        results = []

        for point in points:
            payload = point.payload or {}

            results.append({
                "id": str(point.id),
                "score": point.score,
                "text": payload.get("text", ""),
                "metadata": {
                    key: value
                    for key, value in payload.items()
                    if key != "text"
                },
            })

        return results

    def search_dense(
        self,
        query,
        top_k=5,
        metadata_filter=None,
    ):
        """Search using semantic similarity."""

        dense_vector = self.embedding_service.generate_dense_embeddings(
            [query]
        )[0]

        query_filter = self._build_filter(metadata_filter)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_vector,
            using="dense",
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        return self._format_results(response.points)

    def search_sparse(
        self,
        query,
        top_k=5,
        metadata_filter=None,
    ):
        """Search using keyword-based sparse vectors."""

        sparse_vector = self.embedding_service.generate_sparse_embeddings(
            [query]
        )[0]

        query_filter = self._build_filter(metadata_filter)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(
                indices=[
                    int(value)
                    for value in sparse_vector.indices
                ],
                values=[
                    float(value)
                    for value in sparse_vector.values
                ],
            ),
            using="sparse",
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        return self._format_results(response.points)

    def hybrid_search(
        self,
        query,
        top_k=5,
        candidate_limit=20,
        metadata_filter=None,
    ):
        """Combine dense and sparse retrieval using Reciprocal Rank Fusion."""

        dense_vector = self.embedding_service.generate_dense_embeddings(
            [query]
        )[0]

        sparse_vector = self.embedding_service.generate_sparse_embeddings(
            [query]
        )[0]

        query_filter = self._build_filter(metadata_filter)

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using="dense",
                    filter=query_filter,
                    limit=candidate_limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=[
                            int(value)
                            for value in sparse_vector.indices
                        ],
                        values=[
                            float(value)
                            for value in sparse_vector.values
                        ],
                    ),
                    using="sparse",
                    filter=query_filter,
                    limit=candidate_limit,
                ),
            ],
            query=models.FusionQuery(
                fusion=models.Fusion.RRF
            ),
            limit=top_k,
            with_payload=True,
        )

        return self._format_results(response.points)
