import zipfile
import re
from fastapi import (
    APIRouter,
    Request,
    HTTPException,
    UploadFile,
    File,
    Depends,
    Query,
)
import hashlib
import uuid
from pathlib import Path
from collections import defaultdict
from typing import Literal

from fastapi import (
    APIRouter,
    Request,
    HTTPException,
    UploadFile,
    File,
    Depends,
)
from pydantic import BaseModel, Field

from app.services.ingestion import (
    ingest_file,
    SUPPORTED_EXTENSIONS,
)
from app.core.auth import (
    get_current_user,
    require_roles,
)


router = APIRouter()

DOCUMENTS_DIR = Path("data/documents")
DOCUMENT_VERSIONS_DIR = Path("data/document_versions")
MAX_FILE_SIZE = 20 * 1024 * 1024

def validate_uploaded_document(file_path: Path, extension: str):
    """
    Validate the actual contents of uploaded PDF and DOCX files.
    """

    if extension == ".pdf":
        with file_path.open("rb") as uploaded_file:
            header = uploaded_file.read(1024)

        if b"%PDF-" not in header:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid PDF.",
            )

        return

    if extension == ".docx":
        try:
            with zipfile.ZipFile(file_path, "r") as archive:

                files = archive.infolist()
                filenames = {item.filename for item in files}

                if len(files) > 1000:
                    raise HTTPException(
                        status_code=400,
                        detail="DOCX archive contains too many files.",
                    )

                required_files = {
                    "[Content_Types].xml",
                    "word/document.xml",
                }

                if not required_files.issubset(filenames):
                    raise HTTPException(
                        status_code=400,
                        detail="The uploaded file is not a valid DOCX document.",
                    )

                total_uncompressed_size = 0

                for item in files:
                    name = item.filename

                    if (
                        name.startswith(("/", "\\"))
                        or "\\" in name
                        or ".." in name.split("/")
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail="DOCX archive contains unsafe file paths.",
                        )

                    if item.flag_bits & 0x1:
                        raise HTTPException(
                            status_code=400,
                            detail="Encrypted DOCX files are not supported.",
                        )

                    if name.lower().endswith("vbaproject.bin"):
                        raise HTTPException(
                            status_code=400,
                            detail="Macro-enabled documents are not supported.",
                        )

                    total_uncompressed_size += item.file_size

                    if total_uncompressed_size > 100 * 1024 * 1024:
                        raise HTTPException(
                            status_code=400,
                            detail="DOCX archive expands beyond the allowed size.",
                        )

                    if (
                        item.file_size > 0
                        and item.file_size / max(item.compress_size, 1) > 200
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail="DOCX archive has a suspicious compression ratio.",
                        )

                corrupted_file = archive.testzip()

                if corrupted_file is not None:
                    raise HTTPException(
                        status_code=400,
                        detail="DOCX archive contains corrupted data.",
                    )

        except zipfile.BadZipFile:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid DOCX archive.",
            )

        return

    raise HTTPException(
        status_code=400,
        detail="Unsupported document format.",
    )


# ==================================================
# REQUEST MODELS
# ==================================================

class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Employee question about company documents.",
    )


class LoginRequest(BaseModel):
    username: str = Field(
        min_length=1,
        max_length=50,
    )
    password: str = Field(
        min_length=1,
        max_length=128,
    )


class CreateUserRequest(BaseModel):
    username: str = Field(
        min_length=1,
        max_length=50,
    )
    password: str = Field(
        min_length=12,
        max_length=128,
    )
    role: Literal["admin", "employee", "viewer"]


class DocumentPermissionRequest(BaseModel):
    principal_type: Literal["role", "user"]
    principal_id: str = Field(
        min_length=1,
        max_length=50,
    )


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def indexed_document_exists(vector_store, filename: str) -> bool:
    """
    Check whether a document has indexed chunks in Qdrant.
    """

    offset = None

    while True:
        points, next_offset = vector_store.client.scroll(
            collection_name=vector_store.collection_name,
            limit=100,
            offset=offset,
            with_payload=["source"],
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}

            if payload.get("source") == filename:
                return True

        if next_offset is None:
            return False

        offset = next_offset


def record_audit_event(
    request: Request,
    current_user: dict,
    action: str,
    resource_type: str = None,
    resource_name: str = None,
    details: dict = None,
):
    """
    Record an audit event without interrupting the main operation.
    """

    try:
        client_ip = (
            request.client.host
            if request.client
            else None
        )

        request.app.state.auth_service.log_audit_event(
            action=action,
            actor_user_id=current_user.get("id"),
            actor_username=current_user.get("username"),
            resource_type=resource_type,
            resource_name=resource_name,
            details=details or {},
            ip_address=client_ip,
        )

    except Exception as error:
        print(f"Audit logging error: {error}")


# ==================================================
# AUTHENTICATION
# ==================================================

@router.post("/auth/login")
def login(
    request: Request,
    body: LoginRequest,
):
    """
    Authenticate a user and issue a JWT access token.
    """

    auth_service = request.app.state.auth_service

    user = auth_service.authenticate_user(
        username=body.username,
        password=body.password,
    )

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Incorrect username or password.",
        )

    access_token = auth_service.create_access_token(user)

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in_minutes": auth_service.expire_minutes,
        "user": user,
    }


@router.get("/auth/me")
def get_my_profile(
    current_user: dict = Depends(get_current_user),
):
    """
    Return the authenticated user's profile.
    """

    return {
        "user": current_user,
    }


# ==================================================
# USER MANAGEMENT
# ==================================================

@router.post("/users", status_code=201)
def create_user(
    request: Request,
    body: CreateUserRequest,
    current_user: dict = Depends(require_roles("admin")),
):
    """
    Create a new employee, viewer, or administrator.
    Administrator access only.
    """

    auth_service = request.app.state.auth_service

    try:
        user = auth_service.create_user(
            username=body.username,
            password=body.password,
            role=body.role,
        )

        record_audit_event(
            request=request,
            current_user=current_user,
            action="USER_CREATED",
            resource_type="user",
            resource_name=user["username"],
            details={
                "created_user_id": user["id"],
                "role": user["role"],
            },
        )

        return {
            "status": "success",
            "message": "User created successfully.",
            "user": user,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )


@router.get("/users")
def list_users(
    request: Request,
    current_user: dict = Depends(require_roles("admin")),
):
    """
    List all registered users.
    Administrator access only.
    """

    auth_service = request.app.state.auth_service
    users = auth_service.list_users()

    return {
        "total_users": len(users),
        "users": users,
    }


@router.patch("/users/{user_id}/deactivate")
def deactivate_user(
    user_id: int,
    request: Request,
    current_user: dict = Depends(require_roles("admin")),
):
    """Deactivate a non-administrator account."""

    auth_service = request.app.state.auth_service

    if user_id == current_user["id"]:
        raise HTTPException(
            status_code=400,
            detail="You cannot deactivate your own account.",
        )

    success = auth_service.deactivate_user(user_id)

    if not success:
        raise HTTPException(
            status_code=404,
            detail="User not found or cannot be deactivated.",
        )

    record_audit_event(
        request=request,
        current_user=current_user,
        action="USER_DEACTIVATED",
        resource_type="user",
        resource_name=str(user_id),
        details={"deactivated_user_id": user_id},
    )

    return {
        "status": "success",
        "message": "User account deactivated.",
    }


# ==================================================
# DOCUMENT PERMISSION MANAGEMENT
# ==================================================

@router.get("/documents/{filename}/permissions")
def get_document_permissions(
    filename: str,
    request: Request,
    current_user: dict = Depends(require_roles("admin")),
):
    """
    View all access grants for an indexed document.
    Administrator access only.
    """

    vector_store = request.app.state.vector_store

    if not indexed_document_exists(vector_store, filename):
        raise HTTPException(
            status_code=404,
            detail="Indexed document not found.",
        )

    auth_service = request.app.state.auth_service

    permissions = auth_service.list_document_permissions(
        filename
    )

    return {
        "document": filename,
        "permissions": permissions,
    }


@router.post("/documents/{filename}/permissions")
def grant_document_permission(
    filename: str,
    body: DocumentPermissionRequest,
    request: Request,
    current_user: dict = Depends(require_roles("admin")),
):
    """
    Grant access to a document for a role or individual user.
    Administrator access only.
    """

    vector_store = request.app.state.vector_store

    if not indexed_document_exists(vector_store, filename):
        raise HTTPException(
            status_code=404,
            detail="Indexed document not found.",
        )

    auth_service = request.app.state.auth_service

    try:
        auth_service.grant_document_access(
            document_name=filename,
            principal_type=body.principal_type,
            principal_id=body.principal_id,
        )

        record_audit_event(
            request=request,
            current_user=current_user,
            action="DOCUMENT_ACCESS_GRANTED",
            resource_type="document_permission",
            resource_name=filename,
            details={
                "principal_type": body.principal_type,
                "principal_id": body.principal_id,
            },
        )

        return {
            "status": "success",
            "message": "Document access granted.",
            "document": filename,
            "principal_type": body.principal_type,
            "principal_id": body.principal_id,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )


@router.delete(
    "/documents/{filename}/permissions/{principal_type}/{principal_id}"
)
def revoke_document_permission(
    filename: str,
    principal_type: Literal["role", "user"],
    principal_id: str,
    request: Request,
    current_user: dict = Depends(require_roles("admin")),
):
    """Revoke a role or individual user's document access."""

    auth_service = request.app.state.auth_service

    removed = auth_service.revoke_document_access(
        document_name=filename,
        principal_type=principal_type,
        principal_id=principal_id,
    )

    if not removed:
        raise HTTPException(
            status_code=404,
            detail="Permission grant not found.",
        )

    record_audit_event(
        request=request,
        current_user=current_user,
        action="DOCUMENT_ACCESS_REVOKED",
        resource_type="document_permission",
        resource_name=filename,
        details={
            "principal_type": principal_type,
            "principal_id": principal_id,
        },
    )

    return {
        "status": "success",
        "message": "Document access revoked.",
        "document": filename,
        "principal_type": principal_type,
        "principal_id": principal_id,
    }


# ==================================================
# ASK QUESTIONS
# ==================================================


@router.post("/ask")
def ask_question(
    request: Request,
    body: AskRequest,
    current_user: dict = Depends(
        require_roles("admin", "employee", "viewer")
    ),
):
    """
    Rewrite, retrieve, filter, rerank and generate
    a grounded answer using only accessible documents.
    """

    try:
        query_rewriter = request.app.state.query_rewriter
        retrieval_service = request.app.state.retrieval_service
        reranking_service = request.app.state.reranking_service
        answer_generator = request.app.state.answer_generator
        auth_service = request.app.state.auth_service

        # Rewrite the original question.
        rewritten_question = query_rewriter.rewrite_query(
            body.question
        )

        print(f"\nUser: {current_user['username']}")
        print(f"Role: {current_user['role']}")
        print(f"Original question: {body.question}")
        print(f"Rewritten question: {rewritten_question}")

        # Get documents accessible to this user.
        allowed_documents = auth_service.get_accessible_documents(
            current_user
        )

        # An empty list means the user has no document access.
        if allowed_documents == []:
            retrieved_chunks = []

            print("No accessible documents assigned to this user.")

        else:
            # Retrieve only the current versions of accessible documents.
            # None means administrator access to all registered documents.
            current_version_ids = auth_service.get_current_version_ids(
                allowed_documents
            )

            if not current_version_ids:
                retrieved_chunks = []

                print("No current document versions are available.")

            else:
                metadata_filter = {
                    "version_id": current_version_ids
                }

                retrieved_chunks = retrieval_service.hybrid_search(
                    query=rewritten_question,
                    top_k=20,
                    candidate_limit=20,
                    metadata_filter=metadata_filter,
                )

        print(
            f"Retrieved accessible candidates: "
            f"{len(retrieved_chunks)}"
        )

        # Rerank only the permitted chunks.
        reranked_chunks = reranking_service.rerank(
            query=rewritten_question,
            retrieved_chunks=retrieved_chunks,
            top_k=5,
        )

        print(
            f"Chunks after reranking: "
            f"{len(reranked_chunks)}"
        )

        # Generate an answer using permitted context only.
        result = answer_generator.generate_answer(
            question=body.question,
            retrieved_chunks=reranked_chunks,
        )

        # Record the question in the audit log.
        record_audit_event(
            request=request,
            current_user=current_user,
            action="QUESTION_ASKED",
            resource_type="knowledge_query",
            details={
                "status": result["status"],
                "retrieved_count": result["retrieved_count"],
            },
        )

        return {
            "question": body.question,
            "rewritten_question": rewritten_question,
            "status": result["status"],
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_count": result["retrieved_count"],
            "invalid_citations": result["invalid_citations"],
        }

    except Exception as error:
        print(f"Question processing error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question.",
        )


# ==================================================
# DOCUMENT UPLOAD
# ==================================================


@router.post("/documents/upload", status_code=201)

def upload_document(
    request: Request,
    file: UploadFile = File(...),
    current_user: dict = Depends(require_roles("admin")),
):
    """
    Upload and index a new document version.

    Existing versions are preserved.
    A new version becomes current only after successful indexing
    and database registration.
    """

    saved_path = None
    file_created = False
    indexing_started = False
    db_registered = False

    version_id = str(uuid.uuid4())
    version_number = None
    previous_version_id = None

    auth_service = request.app.state.auth_service
    vector_store = request.app.state.vector_store

    def rollback_upload():
        """Remove resources created by this upload."""

        # Restore the previous database version first.
        if db_registered:
            try:
                auth_service.delete_document_version(
                    version_id=version_id,
                    previous_version_id=previous_version_id,
                )
            except Exception as rollback_error:
                print(
                    "Database rollback error:",
                    rollback_error,
                )

        # Remove newly indexed Qdrant points.
        if indexing_started:
            try:
                vector_store.delete_version(version_id)
            except Exception as rollback_error:
                print(
                    "Qdrant rollback error:",
                    rollback_error,
                )

        # Remove the uploaded file.
        if (
            file_created
            and saved_path is not None
            and saved_path.exists()
        ):
            try:
                saved_path.unlink()
            except OSError as rollback_error:
                print(
                    "File rollback error:",
                    rollback_error,
                )

    try:
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="A filename is required.",
            )

        raw_filename = file.filename.strip()
        filename = Path(raw_filename).name

        if (
            not filename
            or filename != raw_filename
            or filename in {".", ".."}
            or len(filename) > 180
            or any(ord(char) < 32 for char in filename)
            or "/" in filename
            or "\\" in filename
            or ":" in filename
            or filename.endswith((" ", "."))
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid filename.",
            )

        reserved_names = {
            "CON", "PRN", "AUX", "NUL",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        }

        if Path(filename).stem.upper() in reserved_names:
            raise HTTPException(
                status_code=400,
                detail="This filename is reserved and cannot be used.",
            )

        if not filename or filename in {".", ".."}:
            raise HTTPException(
                status_code=400,
                detail="Invalid filename.",
            )

        extension = Path(filename).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Only PDF and DOCX files are supported.",
            )

        # Remember the current version before uploading.
        previous_version = (
            auth_service.get_current_document_version(filename)
        )

        if previous_version:
            previous_version_id = previous_version["version_id"]

        # Determine the next version number.
        existing_versions = auth_service.list_document_versions(
            filename
        )

        version_number = max(
            (
                item["version_number"]
                for item in existing_versions
            ),
            default=0,
        ) + 1

        # Store each version in a separate directory.
        version_directory = (
            DOCUMENT_VERSIONS_DIR
            / filename
            / f"v{version_number}"
        )

        version_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        saved_path = version_directory / filename

        if saved_path.exists():
            raise HTTPException(
                status_code=409,
                detail="This version file already exists.",
            )

        # Save the uploaded file without overwriting anything.
        total_size = 0

        with saved_path.open("xb") as destination:
            file_created = True

            while True:
                content = file.file.read(1024 * 1024)

                if not content:
                    break

                total_size += len(content)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 20 MB upload limit.",
                    )

                destination.write(content)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        # Validate actual file contents before processing.
        validate_uploaded_document(
            file_path=saved_path,
            extension=extension,
        )

        # Calculate SHA-256 hash.
        sha256 = hashlib.sha256()

        with saved_path.open("rb") as source_file:
            for block in iter(
                lambda: source_file.read(1024 * 1024),
                b"",
            ):
                sha256.update(block)

        file_hash = sha256.hexdigest()

        # Extract, clean and split document content.
        chunks = ingest_file(str(saved_path))

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No readable text was found in the document.",
            )

        # Attach version metadata before embedding.
        for chunk in chunks:
            chunk.metadata["source"] = filename
            chunk.metadata["file_path"] = str(saved_path.resolve())
            chunk.metadata["version_id"] = version_id
            chunk.metadata["version_number"] = version_number

        # Generate dense and sparse embeddings.
        embedding_service = request.app.state.embedding_service

        texts = [
            chunk.page_content
            for chunk in chunks
        ]

        embeddings = embedding_service.embed_documents(texts)

        # Index the new version in Qdrant.
        indexing_started = True

        vector_store.insert_documents(
            chunks=chunks,
            embeddings=embeddings,
        )

        # Register the version in SQLite.
        version = auth_service.register_document_version(
            document_name=filename,
            version_id=version_id,
            file_path=str(saved_path.resolve()),
            file_hash=file_hash,
            file_size_bytes=total_size,
            chunks_count=len(chunks),
            uploaded_by=current_user["id"],
        )

        db_registered = True

        if not version:
            raise RuntimeError(
                "Document version registration failed."
            )

        # Verify the database and filesystem version numbers match.
        if version["version_number"] != version_number:
            raise RuntimeError(
                "Version number mismatch between database and file storage."
            )

        # Audit logging should not undo a successful upload.
        try:
            record_audit_event(
                request=request,
                current_user=current_user,
                action="DOCUMENT_VERSION_UPLOADED",
                resource_type="document",
                resource_name=filename,
                details={
                    "version_number": version["version_number"],
                    "version_id": version_id,
                    "chunks_created": len(chunks),
                    "file_size_bytes": total_size,
                },
            )
        except Exception as audit_error:
            print(
                "Upload audit logging error:",
                audit_error,
            )

        print(
            f"Successfully uploaded {filename} "
            f"as Version {version['version_number']}."
        )

        return {
            "status": "success",
            "message": "Document version uploaded and indexed successfully.",
            "document": filename,
            "version_number": version["version_number"],
            "version_id": version_id,
            "file_size_bytes": total_size,
            "chunks_created": len(chunks),
            "file_hash": file_hash,
            "collection": vector_store.collection_name,
        }

    except HTTPException:
        rollback_upload()
        raise

    except Exception as error:
        print(f"Document upload error: {error}")

        rollback_upload()

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the document.",
        )

    finally:
        file.file.close()



# ==================================================
# DOCUMENT LIBRARY
# ==================================================


@router.get("/documents")
def list_documents(
    request: Request,
    current_user: dict = Depends(
        require_roles("admin", "employee", "viewer")
    ),
):
    """
    List current document versions accessible to the current user.
    """

    try:
        vector_store = request.app.state.vector_store
        auth_service = request.app.state.auth_service

        allowed_documents = auth_service.get_accessible_documents(
            current_user
        )

        if allowed_documents == []:
            return {
                "total_documents": 0,
                "documents": [],
            }

        # Get only current versions of accessible documents.
        current_version_ids = auth_service.get_current_version_ids(
            allowed_documents
        )

        if not current_version_ids:
            return {
                "total_documents": 0,
                "documents": [],
            }

        current_version_set = set(current_version_ids)

        documents = {}

        offset = None

        while True:
            points, next_offset = vector_store.client.scroll(
                collection_name=vector_store.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                payload = point.payload or {}

                # Exclude old versions and unregistered documents.
                if payload.get("version_id") not in current_version_set:
                    continue

                source = payload.get("source")

                if not source:
                    continue

                if source not in documents:
                    documents[source] = {
                        "filename": source,
                        "version": payload.get("version_number"),
                        "chunks": 0,
                        "pages": set(),
                    }

                document = documents[source]
                document["chunks"] += 1

                page = payload.get("page_number")

                if page is not None:
                    document["pages"].add(page)

            if next_offset is None:
                break

            offset = next_offset

        document_list = []

        for document in documents.values():
            document_list.append({
                "filename": document["filename"],
                "version": document["version"],
                "chunks": document["chunks"],
                "pages": len(document["pages"]),
            })

        document_list.sort(
            key=lambda item: item["filename"].lower()
        )

        return {
            "total_documents": len(document_list),
            "documents": document_list,
        }

    except Exception as error:
        print(f"Document listing error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve documents.",
        )


@router.get("/documents/{document_name}/versions")
def get_document_versions(
    document_name: str,
    request: Request,
    current_user: dict = Depends(require_roles("admin")),
):
    """Return the version history of a document. Admin only."""

    auth_service = request.app.state.auth_service

    versions = auth_service.list_document_versions(document_name)

    if not versions:
        raise HTTPException(
            status_code=404,
            detail="Document or version history not found.",
        )

    return {
        "document": document_name,
        "total_versions": len(versions),
        "versions": versions,
    }


@router.post(
    "/documents/{document_name}/versions/{version_id}/restore"
)
def restore_document_version(
    document_name: str,
    version_id: str,
    request: Request,
    current_user: dict = Depends(require_roles("admin")),
):
    """Restore a previous version as the current document version."""

    auth_service = request.app.state.auth_service

    versions = auth_service.list_document_versions(document_name)

    target_version = next(
        (
            version
            for version in versions
            if version["version_id"] == version_id
        ),
        None,
    )

    if target_version is None:
        raise HTTPException(
            status_code=404,
            detail="The requested document version was not found.",
        )

    auth_service.restore_document_version(
        document_name=document_name,
        version_id=version_id,
    )

    current_version = auth_service.get_current_document_version(
        document_name
    )

    if (
        not current_version
        or current_version["version_id"] != version_id
    ):
        raise HTTPException(
            status_code=500,
            detail="Failed to restore the requested document version.",
        )

    record_audit_event(
        request=request,
        current_user=current_user,
        action="DOCUMENT_VERSION_RESTORED",
        resource_type="document",
        resource_name=document_name,
        details={
            "restored_version_number": current_version["version_number"],
            "restored_version_id": version_id,
        },
    )

    return {
        "status": "success",
        "message": "Document version restored successfully.",
        "document": document_name,
        "current_version_number": current_version["version_number"],
        "current_version_id": current_version["version_id"],
    }

@router.get("/audit-logs")
def get_audit_logs(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: dict = Depends(require_roles("admin")),
):
    """Retrieve audit history. Administrator access only."""

    auth_service = request.app.state.auth_service

    logs = auth_service.list_audit_logs(
        limit=limit,
        offset=offset,
    )

    return {
        "total_returned": len(logs),
        "limit": limit,
        "offset": offset,
        "logs": logs,
    }
