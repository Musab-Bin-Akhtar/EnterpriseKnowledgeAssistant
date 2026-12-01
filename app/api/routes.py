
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
MAX_FILE_SIZE = 20 * 1024 * 1024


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
    """
    Deactivate a non-administrator account.
    """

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
    """
    Revoke a role or individual user's document access.
    Administrator access only.
    """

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

        # Get the documents accessible to this user.
        allowed_documents = auth_service.get_accessible_documents(
            current_user
        )

        # None means administrator access to all documents.
        # An empty list means no document access.
        if allowed_documents == []:
            retrieved_chunks = []

            print("No accessible documents assigned to this user.")

        else:
            metadata_filter = (
                {"source": allowed_documents}
                if allowed_documents is not None
                else None
            )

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

@router.post("/documents/upload")
def upload_document(
    request: Request,
    file: UploadFile = File(...),
    current_user: dict = Depends(require_roles("admin")),
):
    """
    Upload, process, embed and index a PDF or DOCX document.
    Administrator access only.
    """

    saved_path = None
    file_created = False

    try:
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="A filename is required.",
            )

        # Remove any supplied directory components.
        filename = Path(file.filename).name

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

        DOCUMENTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        saved_path = DOCUMENTS_DIR / filename

        if saved_path.exists():
            raise HTTPException(
                status_code=409,
                detail=(
                    "A file with this name already exists. "
                    "Rename the document before uploading."
                ),
            )

        total_size = 0

        # Exclusive creation prevents overwriting existing files.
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

        # Extract, clean and split document content.
        chunks = ingest_file(str(saved_path))

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No readable text was found in the document.",
            )

        # Generate dense and sparse embeddings.
        embedding_service = request.app.state.embedding_service

        texts = [
            chunk.page_content
            for chunk in chunks
        ]

        embeddings = embedding_service.embed_documents(texts)

        # Insert document chunks into Qdrant.
        vector_store = request.app.state.vector_store

        vector_store.insert_documents(
            chunks=chunks,
            embeddings=embeddings,
        )

        return {
            "status": "success",
            "message": "Document uploaded and indexed successfully.",
            "document": filename,
            "file_size_bytes": total_size,
            "chunks_created": len(chunks),
            "collection": vector_store.collection_name,
        }

    except HTTPException:
        # Only delete files created by this request.
        if (
            file_created
            and saved_path is not None
            and saved_path.exists()
        ):
            saved_path.unlink()

        raise

    except Exception as error:
        print(f"Document upload error: {error}")

        if (
            file_created
            and saved_path is not None
            and saved_path.exists()
        ):
            saved_path.unlink()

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
    List indexed documents accessible to the current user.
    """

    try:
        vector_store = request.app.state.vector_store
        auth_service = request.app.state.auth_service

        # Determine which documents the user can access.
        allowed_documents = auth_service.get_accessible_documents(
            current_user
        )

        # An empty list means no document permissions.
        if allowed_documents == []:
            return {
                "total_documents": 0,
                "documents": [],
            }

        allowed_set = (
            set(allowed_documents)
            if allowed_documents is not None
            else None
        )

        documents = defaultdict(
            lambda: {
                "filename": None,
                "chunks": 0,
                "pages": set(),
            }
        )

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
                source = payload.get("source")

                if not source:
                    continue

                # Exclude documents the user cannot access.
                if (
                    allowed_set is not None
                    and source not in allowed_set
                ):
                    continue

                document = documents[source]

                document["filename"] = source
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
