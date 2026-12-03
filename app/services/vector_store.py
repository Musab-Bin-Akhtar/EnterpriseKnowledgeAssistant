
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
    - Separate vector points for each document version
    """

    def __init__(
        self,
        collection_name: str = "enterprise_documents",
        storage_path: str = "./qdrant_data",
        dense_dimensions: int = 384,
    ):
        self.collection_name = collection_name
        self.dense_dimensions = dense_dimensions

        Path(storage_path).mkdir(
            parents=True,
            exist_ok=True,
        )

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

        Versioned documents receive unique point IDs using version_id.
        This prevents new versions from overwriting older versions.

        Returns:
            list: IDs of the inserted Qdrant points.
        """

        dense_vectors = embeddings["dense"]
        sparse_vectors = embeddings["sparse"]

        if not (
            len(chunks)
            == len(dense_vectors)
            == len(sparse_vectors)
        ):
            raise ValueError(
                "Mismatch between chunks and embedding counts."
            )

        if not chunks:
            raise ValueError("No document chunks were provided.")

        points = []
        point_ids = []

        for index, chunk in enumerate(chunks):

            metadata = dict(chunk.metadata)

            source = metadata.get("source", "unknown")
            page_number = metadata.get("page_number")
            chunk_id = metadata.get("chunk_id", index)
            version_id = metadata.get("version_id")

            # Include version ID so different versions
            # of the same document never overwrite each other.
            if version_id:
                unique_key = (
                    f"{source}|"
                    f"{version_id}|"
                    f"{page_number}|"
                    f"{chunk_id}"
                )
            else:
                # Preserve the previous ID scheme for
                # existing non-versioned callers.
                unique_key = (
                    f"{source}|"
                    f"{page_number}|"
                    f"{chunk_id}"
                )

            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    unique_key,
                )
            )

            payload = {
                "text": chunk.page_content,
                **metadata,
            }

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
            point_ids.append(point_id)

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        print(
            f"Successfully inserted {len(points)} document chunks."
        )

        return point_ids

    def delete_points(self, point_ids):
        """
        Delete specific Qdrant points.

        Useful for rolling back a failed document upload.
        Only the supplied point IDs are deleted.
        """

        if not point_ids:
            return

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(
                points=point_ids
            ),
            wait=True,
        )

        print(
            f"Deleted {len(point_ids)} Qdrant points."
        )

    def delete_version(self, version_id):
        """
        Delete all Qdrant chunks belonging to one document version.

        Older and newer versions remain untouched.
        """

        if not version_id:
            raise ValueError("A version ID is required.")

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="version_id",
                            match=models.MatchValue(
                                value=version_id
                            ),
                        )
                    ]
                )
            ),
            wait=True,
        )

        print(
            f"Deleted Qdrant points for version: {version_id}"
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
