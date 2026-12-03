
# Enterprise Knowledge Assistant Architecture

## 1. Application Architecture

```mermaid
flowchart TD
    U[Employee / Administrator] --> UI[Streamlit Frontend]
    UI --> API[FastAPI Backend]

    API --> AUTH[Authentication and RBAC]
    AUTH --> DB[(SQLite Database)]

    API --> ASK[Question Answering Workflow]
    API --> INGEST[Document Ingestion Workflow]

    ASK --> QR[Query Rewriter]
    QR --> RET[Retrieval Service]

    RET --> DE[Dense Embeddings]
    RET --> SE[Sparse Embeddings]
    DE --> QD[(Qdrant Vector Database)]
    SE --> QD

    QD --> RR[Cross-Encoder Reranker]
    RR --> AG[Gemini Answer Generator]
    AG --> API

    INGEST --> EX[PDF / DOCX Extraction]
    EX --> CL[Text Cleaning and Chunking]
    CL --> EMB[Dense and Sparse Embeddings]
    EMB --> QD
    INGEST --> DB

    API --> RESP[Answer with Source Citations]
    RESP --> UI
    UI --> U
```

## 2. Question Answering Workflow

```mermaid
flowchart TD
    A[User submits question] --> B[FastAPI receives request]
    B --> C[JWT authentication and permission checks]
    C --> D[Query rewriting]
    D --> E[Dense and sparse retrieval]
    E --> F[Qdrant hybrid search]
    F --> G[Metadata and access filtering]
    G --> H[Cross-encoder reranking]
    H --> I[Gemini answer generation]
    I --> J[Citation and answer-status validation]
    J --> K[Return answer and sources]
```

## 3. Document Ingestion Workflow

```mermaid
flowchart TD
    A[Administrator uploads document] --> B[Upload validation]
    B --> C[PDF / DOCX text extraction]
    C --> D[Text cleaning]
    D --> E[Chunking]
    E --> F[Dense and sparse embeddings]
    F --> G[Qdrant vector storage]
    G --> H[Document metadata and version registration]
    H --> I[Document available for authorized retrieval]
```

## 4. Main Components

| Component | Responsibility |
|---|---|
| Streamlit | User interface |
| FastAPI | API and application workflows |
| Authentication service | JWT, users, roles and permissions |
| SQLite | User, version and audit metadata |
| Qdrant | Vector storage and retrieval |
| Embedding models | Dense and sparse representations |
| Retrieval service | Hybrid search and metadata filtering |
| Cross-encoder | Reranking |
| Gemini | Query rewriting and answer generation |
| Ingestion service | Extraction, cleaning and chunking |
