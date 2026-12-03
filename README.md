# Enterprise Knowledge Assistant

**Technical Project Documentation**  
1.0 | December 2026


## 1. Project Overview

Enterprise Knowledge Assistant is a retrieval-augmented generation (RAG) application designed to help users ask questions about an organization's internal documents. It ingests PDF and DOCX files, indexes their content, retrieves relevant passages for a question, and uses a large language model to produce a response with source references.

The application combines a FastAPI backend with a Streamlit user interface. It includes authentication, role-based authorization, document-level permissions, document version history, and audit logging.

> **Note:** This document describes the implementation and test status shared during the development conversation. Exact environment-variable names and any deployment-specific values should be confirmed against the local .env.example and source code before publishing.


## 2. Key Features

- PDF and DOCX document ingestion.
- Text cleaning and chunking before indexing.
- Dense semantic embeddings and sparse BM25 representations.
- Qdrant vector storage with hybrid retrieval.
- Query rewriting and cross-encoder reranking.
- Gemini-based answer generation grounded in retrieved document passages.
- Source citations and citation validation.
- FastAPI REST API and interactive Swagger documentation.
- Streamlit frontend.
- JWT authentication and role-based access control.
- Document-level access grants and revocation.
- Document version registration, history, and restore.
- Audit events for important user and document actions.


## 3. Architecture

The system follows a modular RAG architecture. The frontend sends authenticated requests to the FastAPI API. The API validates the user and permissions, coordinates retrieval and generation services, and returns the answer and supporting source information.

| Layer | Responsibility |
| --- | --- |
| Streamlit frontend | User login, document interaction, question submission, and result display. |
| FastAPI API | HTTP endpoints, request validation, authentication dependencies, authorization, and orchestration. |
| Authentication service | User records, password authentication, JWT handling, roles, document permissions, version metadata, and audit records. |
| Ingestion pipeline | Load PDF/DOCX content, clean text, split it into chunks, and attach metadata. |
| Embedding and retrieval | Generate dense and sparse representations, search Qdrant, apply metadata and permission filters, and rerank candidates. |
| Answer generation | Use Gemini with retrieved context to create an answer and source citations. |
| Persistence | Embedded Qdrant storage for vector points; SQLite-backed application metadata; local files for uploaded document versions. |

Conceptual request flow: User → Streamlit → FastAPI → authentication and access checks → query rewriting → hybrid retrieval in Qdrant → reranking → Gemini answer generation → response with citations → Streamlit.


## 4. Technology Stack

| Technology | Use in the project |
| --- | --- |
| Python 3.12 | Application runtime and development environment. |
| FastAPI | Backend API framework. |
| Streamlit | Frontend interface. |
| Qdrant local mode | Vector database and retrieval index. |
| Sentence Transformers (all-MiniLM-L6-v2) | Dense text embeddings. |
| Qdrant/bm25 | Sparse lexical representation for hybrid search. |
| Cross-Encoder (ms-marco-MiniLM-L-6-v2) | Reranking retrieved passages. |
| Google Gemini via google-genai | LLM answer generation. |
| SQLite | Application metadata including users, permissions, versions, and audit logs. |
| PyMuPDF / python-docx ecosystem | Document parsing support, depending on installed loader implementation. |


## 5. Repository Structure

The following is a conceptual structure based on the modules and paths used during development. Keep the actual tree from your local repository as the source of truth; additional files may exist.

```text
EnterpriseKnowledgeAssistant/
├── app/
│   ├── main.py                 # FastAPI application and lifespan
│   ├── api/
│   │   └── routes.py           # REST API endpoints
│   ├── core/
│   │   └── auth.py             # Authentication dependencies and role checks
│   └── services/
│       ├── auth_service.py     # Users, permissions, versions, audit records
│       ├── ingestion.py        # Document ingestion pipeline
│       ├── document_loader.py  # PDF/DOCX loading
│       ├── text_cleaner.py     # Text cleaning
│       └── chunker.py          # Chunk splitting
├── frontend/
│   └── streamlit_app.py        # Streamlit interface
├── scripts/                    # Utility and migration scripts
├── data/
│   ├── documents/              # Legacy/base document storage if used
│   └── document_versions/      # Versioned uploaded files
├── qdrant_data/                # Embedded Qdrant persistence
├── .env                        # Local secrets; never commit
└── README.md
```


## 6. Setup and Local Execution

The project was developed on Windows using PowerShell and a Python 3.12 virtual environment. The commands below assume the repository root is the current directory.

```text
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies (if requirements.txt is present)
pip install -r requirements.txt

# 3. Start the FastAPI backend
uvicorn app.main:app --reload

# 4. In a second PowerShell terminal, activate the environment
.\.venv\Scripts\Activate.ps1

# 5. Start the Streamlit frontend
streamlit run frontend/streamlit_app.py
```

Local endpoints used during testing:

- API base URL: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

> **Note:** Embedded Qdrant local storage should not be opened concurrently by multiple independent processes. Stop the API and frontend before running standalone scripts that open the same Qdrant storage directory.


## 7. Configuration and Secrets

The application uses environment-based configuration. The local .env file contains secrets and must not be committed or included in screenshots, logs, or public documentation.

- Configure the Gemini API key through the environment variable expected by the application.
- Configure a long, random JWT signing secret.
- Keep database and storage paths consistent across application restarts.
- Use a separate production configuration rather than copying development secrets.
- Create a sanitized .env.example containing variable names and safe placeholder values only.

> **Note:** The exact environment variable names were not confirmed in the project excerpts available for this document. Copy the names directly from the configuration-loading code when creating .env.example.


## 8. API Reference

The following 14 application paths were confirmed from the generated OpenAPI schema during final verification.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | / | Root/API welcome endpoint. |
| GET | /health | Health and service readiness check. |
| POST | /auth/login | Authenticate and obtain an access token. |
| GET | /auth/me | Return the authenticated user's profile. |
| GET | /users | List users; authorization is role-restricted. |
| POST | /users | Create a user; authorization is role-restricted. |
| PATCH | /users/{user_id}/deactivate | Deactivate a user. |
| GET | /documents/{filename}/permissions | List document permissions. |
| POST | /documents/{filename}/permissions | Grant document access. |
| DELETE | /documents/{filename}/permissions/{principal_type}/{principal_id} | Revoke document access. |
| POST | /ask | Submit a question for RAG answering. |
| POST | /documents/upload | Upload and index a document version. |
| GET | /documents | List available documents. |
| GET | /documents/{document_name}/versions | List a document's versions. |
| POST | /documents/{document_name}/versions/{version_id}/restore | Restore a previous version. |
| GET | /audit-logs | List audit events; admin access required. |

Note: The table lists the application endpoints returned by OpenAPI. Confirm request schemas, response models, and authorization requirements in Swagger at /docs before integrating another client.


## 9. Retrieval and Answering Workflow

1. Receive the user's question through the /ask endpoint.
2. Authenticate the request and determine which documents the user may access.
3. Rewrite or expand the query when the query-rewriting service is enabled.
4. Generate dense and sparse query representations.
5. Perform hybrid retrieval against Qdrant, applying allowed-document and current-version filters.
6. Rerank candidate passages with the cross-encoder.
7. Pass the selected context to Gemini for answer generation.
8. Validate and return source citations and answer status with the response.

The project evaluation shared during development reported 100% answer-status accuracy, 100% citation validation, 100% source coverage, and 96.88% citation grounding. These are the reported results for that evaluation set, not a guarantee of performance on arbitrary documents or questions.


## 10. Authentication, Authorization, and Data Controls

- JWT bearer authentication protects secured endpoints.
- Users have roles, including administrator and employee-level access.
- Role checks are performed against the current user record.
- Inactive or deleted users are rejected even if they possess an older token.
- Document-level permissions determine which documents a user may retrieve.
- Retrieval is restricted to documents the user is authorized to access.
- Version-aware retrieval uses the current document version unless a workflow explicitly targets another version.
- Audit records capture important actions such as authentication, user administration, permission changes, questions, uploads, and version restores.

Authentication hardening tests reported as passed: missing token returns 401; invalid token returns 401; employee access to an admin-only endpoint returns 403; authorized admin access succeeds; and a deactivated user's existing token is rejected with 401.


## 11. Document Upload and Version Management

Documents are uploaded through the admin-protected upload endpoint. The ingestion pipeline extracts and cleans content, creates chunks, attaches metadata, generates embeddings, and indexes the content in Qdrant. Version metadata is recorded in the application database.

- Supported upload formats: PDF and DOCX.
- Maximum upload size configured during development: 20 MB.
- Uploaded versions are stored separately rather than overwriting the prior version.
- Version history is available through the document versions endpoint.
- An earlier version can be restored through the restore endpoint.
- Upload rollback logic is intended to remove database registration, indexed points, and the saved file if a later upload stage fails.

> **Note:** The upload validator is a format and archive safety check, not antivirus or malware scanning. Production deployments should consider malware scanning, stricter content inspection, rate limits, and storage quotas.


## 12. Audit Logging

Audit logs provide a record of selected security- and document-related actions. Administrators can retrieve records through GET /audit-logs. Audit entries include fields such as actor, action, resource, details, IP address, and timestamp where available.

Audit logs are operational records. Restrict access, define a retention policy, and avoid recording passwords, bearer tokens, API keys, or unnecessary sensitive document content.


## 13. Verification and Testing

The following checks were performed or reported during the development conversation:

- Python compilation checks using compileall and py_compile.
- OpenAPI schema generation confirmed 14 application paths.
- GET /health returned healthy, with Qdrant connected and the enterprise_documents collection available.
- Health output reported 18 stored Qdrant points at the time of the check.
- Authentication hardening checks passed as listed above.
- Document-level permission tests passed.
- Document version migration and version-aware retrieval were tested.
- Version history and restore endpoints were tested.
- Audit log initialization and endpoint access were tested.
- Frontend and core application services were reported as initialized and tested.

The 18-point count is a snapshot from the reported health check and may change as documents are uploaded, replaced, or restored. Run the checks again after changing data or configuration.


## 14. Deployment Checklist

- Use a production-grade ASGI server configuration and a reverse proxy with HTTPS.
- Disable development reload and debug settings.
- Restrict CORS to the actual frontend origins.
- Use strong, rotated secrets and a managed secret store.
- Protect Swagger/OpenAPI routes if they should not be public.
- Use persistent, backed-up storage for SQLite, document files, and Qdrant data.
- Ensure only one process opens a given embedded Qdrant storage path; for multi-worker or multi-instance deployment, use a separately hosted Qdrant service.
- Add upload rate limits, request limits, malware scanning, and monitoring.
- Define backup, restore, retention, and incident-response procedures.
- Test access controls and document isolation in the deployed environment.


## 15. Known Limitations and Next Improvements

- Embedded Qdrant local mode is best suited to local development and single-process deployments; scale-out deployment needs a server-backed vector database configuration.
- Upload validation does not replace antivirus or malware scanning.
- LLM answers can still be incomplete or incorrect; users should verify important decisions against cited source documents.
- Evaluation metrics are dataset-dependent and should be re-run on representative organizational content.
- Production readiness requires operational controls such as monitoring, backups, rate limiting, and deployment secrets management.


## 16. Troubleshooting

| Symptom | Suggested check |
| --- | --- |
| API does not start | Activate the intended virtual environment, check dependency installation, .env configuration, and startup traceback. |
| Qdrant storage lock or access error | Stop other processes using the same qdrant_data directory before starting another process or script. |
| Gemini request fails | Confirm the API key is configured in the environment and that the model/API access is available. |
| 401 Unauthorized | Log in again and use a valid bearer token. |
| 403 Forbidden | Confirm the account role and document-level permission. |
| Document not returned | Check upload result, indexing status, allowed-document permissions, and whether the current version is indexed. |
| No citations or weak answer | Check that the source document contains the requested information and that retrieval returns relevant chunks. |


## 17. Project Summary

Enterprise Knowledge Assistant demonstrates an end-to-end RAG application with document ingestion, hybrid retrieval, reranking, LLM-based answering, citations, authentication, document permissions, version management, and audit logging. It is suitable as a portfolio project and a foundation for a controlled internal knowledge-search application. Before public or production deployment, complete the security, operational, and environment-specific checks in this document.
