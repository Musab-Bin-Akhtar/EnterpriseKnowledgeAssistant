
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

# Load environment variables before initializing services.
load_dotenv()

# Authentication
from app.services.auth_service import AuthService

# Existing RAG services
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retrieval_service import RetrievalService
from app.services.answer_generator import AnswerGenerator
from app.services.query_rewriter import QueryRewriter
from app.services.reranking_service import RerankingService

# API routes
from app.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and manage shared application services."""

    print("\nInitializing Enterprise Knowledge Assistant...")

    # Initialize references for safe shutdown.
    vector_store = None
    answer_generator = None
    query_rewriter = None
    reranking_service = None

    try:
        # 0. Initialize authentication
        print("\n[0/7] Initializing authentication...")

        auth_service = AuthService()

        app.state.auth_service = auth_service

        print("Authentication initialized successfully.")

        # 1. Initialize Qdrant
        print("\n[1/7] Connecting to Qdrant...")

        vector_store = VectorStore()

        if not vector_store.client.collection_exists(
            vector_store.collection_name
        ):
            raise RuntimeError(
                "Qdrant collection does not exist. "
                "Run document ingestion and indexing first."
            )

        print("Qdrant connected successfully.")

        # 2. Initialize embedding service
        print("\n[2/7] Loading embedding models...")

        embedding_service = EmbeddingService()

        print("Embedding models loaded successfully.")

        # 3. Initialize retrieval service
        print("\n[3/7] Initializing retrieval service...")

        retrieval_service = RetrievalService(
            vector_store=vector_store,
            embedding_service=embedding_service,
        )

        print("Retrieval service initialized successfully.")

        # 4. Initialize Gemini answer generator
        print("\n[4/7] Initializing Gemini answer generator...")

        answer_generator = AnswerGenerator()

        print("Gemini answer generator initialized successfully.")

        # 5. Initialize Gemini query rewriter
        print("\n[5/7] Initializing Gemini query rewriter...")

        query_rewriter = QueryRewriter()

        print("Gemini query rewriter initialized successfully.")

        # 6. Initialize reranking service
        print("\n[6/7] Loading reranking model...")

        reranking_service = RerankingService()

        print("Reranking service initialized successfully.")

        # Register all services in FastAPI application state.
        app.state.vector_store = vector_store
        app.state.embedding_service = embedding_service
        app.state.retrieval_service = retrieval_service
        app.state.answer_generator = answer_generator
        app.state.query_rewriter = query_rewriter
        app.state.reranking_service = reranking_service

        print("\nAll services initialized successfully.")
        print("Enterprise Knowledge Assistant API is ready.")

        yield

    finally:
        print("\nShutting down services...")

        # Close query rewriter if it provides a close method.
        if query_rewriter is not None:
            close_method = getattr(
                query_rewriter,
                "close",
                None,
            )

            if callable(close_method):
                try:
                    close_method()
                    print("Query rewriter closed.")
                except Exception as error:
                    print(f"Query rewriter shutdown warning: {error}")

        # Close Gemini answer generator.
        if answer_generator is not None:
            try:
                answer_generator.close()
                print("Answer generator closed.")
            except Exception as error:
                print(f"Answer generator shutdown warning: {error}")

        # Close Qdrant local storage.
        if vector_store is not None:
            try:
                vector_store.close()
                print("Qdrant connection closed.")
            except Exception as error:
                print(f"Qdrant shutdown warning: {error}")

        print("Shutdown completed.")


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Enterprise Knowledge Assistant API",
    description=(
        "A RAG-based assistant for querying company policies, "
        "SOPs, HR documents, and internal guidelines. "
        "Includes JWT authentication and role-based access control."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


# ==================================================
# ROOT ENDPOINT
# ==================================================

@app.get("/")
def root():
    return {
        "message": "Enterprise Knowledge Assistant API is running.",
        "version": "1.1.0",
        "docs": "/docs",
        "health": "/health",
    }


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/health")
def health_check():
    """Check the status of application services."""

    # Avoid accessing application state before startup.
    if not hasattr(app.state, "vector_store"):
        return {
            "status": "starting",
            "message": "Application services are initializing.",
        }

    vector_store = app.state.vector_store

    info = vector_store.client.get_collection(
        vector_store.collection_name
    )

    return {
        "status": "healthy",
        "qdrant": "connected",
        "collection": vector_store.collection_name,
        "stored_points": info.points_count,
        "services": {
            "authentication": "initialized",
            "embeddings": "initialized",
            "retrieval": "initialized",
            "answer_generator": "initialized",
            "query_rewriter": "initialized",
            "reranking": "initialized",
        },
    }


# ==================================================
# REGISTER API ROUTES
# ==================================================

app.include_router(router)
