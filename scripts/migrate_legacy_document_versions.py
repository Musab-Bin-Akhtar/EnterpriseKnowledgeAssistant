
import argparse
import hashlib
import uuid

from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from app.services.auth_service import AuthService
from app.services.vector_store import VectorStore


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

LEGACY_DOCUMENTS = [
    "Company SOP.pdf",
    "Employee Handbook.pdf",
    "HR Leave Policy.pdf",
    "HR_Leave_Policy_2026.pdf",
]


def calculate_file_hash(file_path):
    """Calculate SHA-256 hash without loading the whole file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def prepare_migration(auth_service, vector_store):
    """Validate all legacy documents before making changes."""

    points = vector_store.get_all_points()

    registered = {
        item["document_name"]
        for item in auth_service.list_versioned_documents()
    }

    admin_users = [
        user
        for user in auth_service.list_users()
        if user["role"] == "admin" and user["is_active"]
    ]

    if not admin_users:
        raise RuntimeError("No active administrator account found.")

    admin_id = admin_users[0]["id"]

    migration_items = []

    for document_name in LEGACY_DOCUMENTS:

        if document_name in registered:
            print(f"Already registered, skipping: {document_name}")
            continue

        file_path = DOCUMENTS_DIR / document_name

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Original document is missing: {file_path}"
            )

        document_points = [
            point
            for point in points
            if point.payload
            and point.payload.get("source") == document_name
        ]

        if not document_points:
            raise RuntimeError(
                f"No Qdrant points found for {document_name}"
            )

        version_id = str(uuid.uuid4())

        migration_items.append({
            "document_name": document_name,
            "version_id": version_id,
            "file_path": file_path,
            "file_hash": calculate_file_hash(file_path),
            "file_size_bytes": file_path.stat().st_size,
            "chunks_count": len(document_points),
            "point_ids": [point.id for point in document_points],
            "uploaded_by": admin_id,
        })

    return migration_items


def migrate_document(auth_service, vector_store, item):
    """Assign version metadata and register Version 1."""

    document_name = item["document_name"]
    version_id = item["version_id"]

    print(f"\nMigrating: {document_name}")

    # Preserve existing embeddings and payload fields.
    # Only add the version metadata.
    vector_store.client.set_payload(
        collection_name=vector_store.collection_name,
        payload={
            "version_id": version_id,
            "version_number": 1,
        },
        points=item["point_ids"],
        wait=True,
    )

    # Register Version 1 and make it current.
    version = auth_service.register_document_version(
        document_name=document_name,
        version_id=version_id,
        file_path=str(item["file_path"]),
        file_hash=item["file_hash"],
        file_size_bytes=item["file_size_bytes"],
        chunks_count=item["chunks_count"],
        uploaded_by=item["uploaded_by"],
    )

    if not version:
        raise RuntimeError(
            f"Version registration failed for {document_name}"
        )

    print("Version registered successfully.")
    print(f"Version number: {version['version_number']}")
    print(f"Version ID: {version['version_id']}")
    print(f"Qdrant chunks: {item['chunks_count']}")


def main():
    parser = argparse.ArgumentParser(
        description="Migrate existing documents to version 1."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the migration. Without this flag, only validate.",
    )

    args = parser.parse_args()

    auth_service = AuthService()
    vector_store = VectorStore()

    try:
        print("=" * 60)
        print("LEGACY DOCUMENT VERSION MIGRATION")
        print("=" * 60)

        items = prepare_migration(
            auth_service,
            vector_store,
        )

        if not items:
            print("\nNo documents require migration.")
            return

        print("\nMigration preflight:")
        print(f"Documents to migrate: {len(items)}")

        for item in items:
            print(
                f"- {item['document_name']} | "
                f"{item['chunks_count']} chunks | "
                f"{item['file_size_bytes']} bytes"
            )

        if not args.apply:
            print("\nDRY RUN COMPLETE.")
            print("No database or Qdrant changes were made.")
            print(
                "\nAfter reviewing the output, run with --apply "
                "to perform the migration."
            )
            return

        print("\nApplying migration...")

        for item in items:
            migrate_document(
                auth_service,
                vector_store,
                item,
            )

        print("\n" + "=" * 60)
        print("MIGRATION COMPLETED")
        print("=" * 60)

        print("\nRegistered documents:")

        for document in auth_service.list_versioned_documents():
            print(
                f"- {document['document_name']} | "
                f"V{document['version_number']} | "
                f"Current: {document['version_id']}"
            )

    finally:
        vector_store.close()


if __name__ == "__main__":
    main()
