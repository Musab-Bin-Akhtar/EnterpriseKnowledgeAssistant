
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models


class VectorStore:
    """
    Manage Qdrant local vector storage.

    Stores:
    - Dense embeddings (384 dimensions)
    - Sparse embeddings (BM25)
    - Original document text
    - Document metadata
    """

    def __init__(
        self,
        collection_name: str = "enterprise_documents",
        storage_path: str = "./qdrant_data",
        dense_dimensions: int = 384,
    ):
        self.collection_name = collection_name
        self.dense_dimensions = dense_dimensions

        # Ensure storage directory exists
        Path(storage_path).mkdir(
            parents=True,
            exist_ok=True,
        )

        # Initialize Qdrant in local mode
        self.client = QdrantClient(
            path=storage_path
        )

    def create_collection(self):
        """Create a collection with dense and sparse vectors."""

        if self.client.collection_exists(
            collection_name=self.collection_name
        ):
            print(
                f"Collection '{self.collection_name}' already exists."
            )
            return

        self.client.create_collection(
            collection_name=self.collection_name,

            vectors_config={
                "dense": models.VectorParams(
                    size=self.dense_dimensions,
                    distance=models.Distance.COSINE,
                )
            },

            sparse_vectors_config={
                "sparse": models.SparseVectorParams()
            },
        )

        print(
            f"Collection '{self.collection_name}' created successfully."
        )

    def insert_documents(self, chunks, embeddings):
        """
        Insert document chunks and their dense/sparse embeddings.

        Uses deterministic UUIDs to avoid duplicate points
        when the same document chunks are inserted again.
        """

        dense_vectors = embeddings["dense"]
        sparse_vectors = embeddings["sparse"]

        # Validate embedding counts
        if not (
            len(chunks)
            == len(dense_vectors)
            == len(sparse_vectors)
        ):
            raise ValueError(
                "Mismatch between chunks and embedding counts."
            )

        points = []

        for index, chunk in enumerate(chunks):

            metadata = chunk.metadata

            # Generate a deterministic UUID
            unique_key = (
                f"{metadata.get('source', 'unknown')}|"
                f"{metadata.get('page_number')}|"
                f"{metadata.get('chunk_id', index)}"
            )

            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    unique_key,
                )
            )

            # Prepare payload
            payload = {
                "text": chunk.page_content,
                **metadata,
            }

            # Create Qdrant point
            point = models.PointStruct(
                id=point_id,

                vector={
                    "dense": dense_vectors[index],

                    "sparse": models.SparseVector(
                        indices=[
                            int(value)
                            for value in sparse_vectors[index].indices
                        ],

                        values=[
                            float(value)
                            for value in sparse_vectors[index].values
                        ],
                    ),
                },

                payload=payload,
            )

            points.append(point)

        # Insert or update points
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        print(
            f"Successfully inserted {len(points)} document chunks."
        )

    def collection_info(self):
        """Display collection statistics."""

        info = self.client.get_collection(
            collection_name=self.collection_name
        )

        print("\n========== COLLECTION INFORMATION ==========")

        print("Collection:", self.collection_name)
        print("Points count:", info.points_count)
        print("Indexed vectors:", info.indexed_vectors_count)
        print("Status:", info.status)

        return info

    
    def get_all_points(self, limit: int = 100):
        """Retrieve all stored points using Qdrant pagination."""

        all_points = []
        offset = None

        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            all_points.extend(points)

            if next_offset is None:
                break

            offset = next_offset

        return all_points


    def delete_collection(self):
        """Delete the entire collection."""

        if self.client.collection_exists(
            collection_name=self.collection_name
        ):
            self.client.delete_collection(
                collection_name=self.collection_name
            )

            print(
                f"Collection '{self.collection_name}' deleted."
            )
        else:
            print("Collection does not exist.")

    def close(self):
        """Close the Qdrant client."""

        self.client.close()
        print("Qdrant connection closed.")
