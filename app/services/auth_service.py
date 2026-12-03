import json
import hashlib
import hmac
import os
import secrets
import sqlite3

from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt


class AuthService:
    """Manage authentication, users, document permissions and versions."""

    VALID_ROLES = {"admin", "employee", "viewer"}
    VALID_PRINCIPAL_TYPES = {"role", "user"}
    SHARED_ROLES = {"employee", "viewer"}

    def __init__(self, database_path="data/users.db"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.secret_key = os.getenv("JWT_SECRET_KEY", "")

        self.expire_minutes = int(
            os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60")
        )

        if len(self.secret_key) < 32:
            raise RuntimeError(
                "JWT_SECRET_KEY must contain at least 32 characters."
            )

        if self.expire_minutes < 1:
            raise RuntimeError(
                "JWT_ACCESS_TOKEN_EXPIRE_MINUTES must be positive."
            )

        self._initialize_database()
        self._create_initial_admin()

    # ==================================================
    # DATABASE CONNECTION
    # ==================================================

    def _connect(self):
        connection = sqlite3.connect(
            self.database_path,
            timeout=10,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize_database(self):
        """Initialize authentication, permissions and version tables."""

        with self._connect() as connection:

            # Existing user table
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK(role IN ('admin', 'employee', 'viewer')),
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )

            # Audit logs
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_user_id INTEGER,
                    actor_username TEXT,
                    action TEXT NOT NULL,
                    resource_type TEXT,
                    resource_name TEXT,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    ip_address TEXT,
                    created_at TEXT NOT NULL,

                    FOREIGN KEY(actor_user_id)
                        REFERENCES users(id)
                        ON DELETE SET NULL
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_audit_logs_created_at
                ON audit_logs(created_at)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_audit_logs_actor
                ON audit_logs(actor_user_id)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_audit_logs_action
                ON audit_logs(action)
                """
            )

            # Existing document permissions table.
            # Its structure and existing records are preserved.
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS document_permissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_name TEXT NOT NULL,
                    principal_type TEXT NOT NULL
                        CHECK(principal_type IN ('role', 'user')),
                    principal_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,

                    UNIQUE(
                        document_name,
                        principal_type,
                        principal_id
                    )
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_document_permissions_document
                ON document_permissions(document_name)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_document_permissions_principal
                ON document_permissions(
                    principal_type,
                    principal_id
                )
                """
            )

            # New logical document registry
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_name TEXT PRIMARY KEY,
                    current_version_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            # New document version history
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS document_versions (
                    version_id TEXT PRIMARY KEY,
                    document_name TEXT NOT NULL,
                    version_number INTEGER NOT NULL,
                    file_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    chunks_count INTEGER NOT NULL DEFAULT 0,
                    uploaded_by INTEGER,
                    created_at TEXT NOT NULL,

                    UNIQUE(document_name, version_number),

                    FOREIGN KEY(document_name)
                        REFERENCES documents(document_name)
                        ON DELETE CASCADE,

                    FOREIGN KEY(uploaded_by)
                        REFERENCES users(id)
                        ON DELETE SET NULL
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_document_versions_document
                ON document_versions(document_name)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_document_versions_created
                ON document_versions(created_at)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_document_versions_hash
                ON document_versions(file_hash)
                """
            )

    # ==================================================
    # PASSWORD HASHING
    # ==================================================

    @staticmethod
    def _hash_password(password, salt):
        return hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=2**14,
            r=8,
            p=1,
            dklen=64,
        )

    # ==================================================
    # INITIAL ADMINISTRATOR
    # ==================================================

    def _create_initial_admin(self):
        username = os.getenv("ADMIN_USERNAME", "").strip()
        password = os.getenv("ADMIN_PASSWORD", "")

        if not username or not password:
            raise RuntimeError(
                "ADMIN_USERNAME and ADMIN_PASSWORD must be configured."
            )

        if len(username) > 50:
            raise RuntimeError(
                "Administrator username cannot exceed 50 characters."
            )

        if len(password) < 12:
            raise RuntimeError(
                "Initial administrator password must contain "
                "at least 12 characters."
            )

        with self._connect() as connection:
            existing = connection.execute(
                """
                SELECT id
                FROM users
                WHERE username = ?
                """,
                (username,),
            ).fetchone()

            if existing:
                return

            salt = secrets.token_bytes(16)
            password_hash = self._hash_password(password, salt)

            connection.execute(
                """
                INSERT INTO users (
                    username,
                    password_hash,
                    password_salt,
                    role,
                    is_active,
                    created_at
                )
                VALUES (?, ?, ?, 'admin', 1, ?)
                """,
                (
                    username,
                    password_hash.hex(),
                    salt.hex(),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

        print("Initial administrator account created.")

    # ==================================================
    # USER SERIALIZATION
    # ==================================================

    @staticmethod
    def _public_user(row):
        if row is None:
            return None

        return {
            "id": row["id"],
            "username": row["username"],
            "role": row["role"],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"],
        }

    # ==================================================
    # USER AUTHENTICATION
    # ==================================================

    def authenticate_user(self, username, password):
        username = username.strip()

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM users
                WHERE username = ?
                """,
                (username,),
            ).fetchone()

        if row is None or not row["is_active"]:
            self.log_audit_event(
                action="LOGIN_FAILED",
                actor_username=username,
                resource_type="authentication",
                resource_name=username,
                details={"reason": "Invalid credentials or inactive account"},
            )
            return None

        salt = bytes.fromhex(row["password_salt"])
        expected_hash = bytes.fromhex(row["password_hash"])

        actual_hash = self._hash_password(password, salt)

        if not hmac.compare_digest(actual_hash, expected_hash):
            self.log_audit_event(
                action="LOGIN_FAILED",
                actor_user_id=row["id"],
                actor_username=row["username"],
                resource_type="authentication",
                resource_name=username,
                details={"reason": "Invalid credentials or inactive account"},
            )
            return None

        user = self._public_user(row)

        self.log_audit_event(
            action="LOGIN_SUCCESS",
            actor_user_id=user["id"],
            actor_username=user["username"],
            resource_type="authentication",
            resource_name=username,
        )

        return user

    # ==================================================
    # JWT TOKEN MANAGEMENT
    # ==================================================

    def create_access_token(self, user):
        now = datetime.now(timezone.utc)

        payload = {
            "sub": str(user["id"]),
            "username": user["username"],
            "role": user["role"],
            "iat": now,
            "exp": now + timedelta(minutes=self.expire_minutes),
        }

        return jwt.encode(
            payload,
            self.secret_key,
            algorithm="HS256",
        )

    def decode_access_token(self, token):
        return jwt.decode(
            token,
            self.secret_key,
            algorithms=["HS256"],
        )

    # ==================================================
    # USER MANAGEMENT
    # ==================================================

    def get_user_by_id(self, user_id):
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()

        if row is None or not row["is_active"]:
            return None

        return self._public_user(row)

    def create_user(self, username, password, role):
        username = username.strip()

        if not username or len(username) > 50:
            raise ValueError(
                "Username must contain between 1 and 50 characters."
            )

        if len(password) < 12:
            raise ValueError(
                "Password must contain at least 12 characters."
            )

        if len(password) > 128:
            raise ValueError(
                "Password cannot exceed 128 characters."
            )

        if role not in self.VALID_ROLES:
            raise ValueError("Invalid user role.")

        salt = secrets.token_bytes(16)
        password_hash = self._hash_password(password, salt)

        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO users (
                        username,
                        password_hash,
                        password_salt,
                        role,
                        is_active,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, 1, ?)
                    """,
                    (
                        username,
                        password_hash.hex(),
                        salt.hex(),
                        role,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )

                user_id = cursor.lastrowid

        except sqlite3.IntegrityError:
            raise ValueError("This username already exists.")

        return self.get_user_by_id(user_id)

    def list_users(self):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM users
                ORDER BY id ASC
                """
            ).fetchall()

        return [self._public_user(row) for row in rows]

    def deactivate_user(self, user_id):
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE users
                SET is_active = 0
                WHERE id = ?
                  AND role != 'admin'
                """,
                (user_id,),
            )

            return cursor.rowcount > 0

    # ==================================================
    # DOCUMENT ACCESS RETRIEVAL
    # ==================================================

    def get_accessible_documents(self, user):
        """
        Return:
            None: Administrator can access all documents.
            []: User has no document permissions.
            list: Names of permitted documents.
        """

        if user["role"] == "admin":
            return None

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT document_name
                FROM document_permissions
                WHERE
                    (
                        principal_type = 'role'
                        AND principal_id = ?
                    )
                    OR
                    (
                        principal_type = 'user'
                        AND principal_id = ?
                    )
                ORDER BY document_name ASC
                """,
                (
                    user["role"],
                    str(user["id"]),
                ),
            ).fetchall()

        return [row["document_name"] for row in rows]

    # ==================================================
    # DOCUMENT PERMISSIONS
    # ==================================================

    def grant_document_access(
        self,
        document_name,
        principal_type,
        principal_id,
    ):
        document_name = document_name.strip()

        if not document_name:
            raise ValueError("Document name cannot be empty.")

        if principal_type not in self.VALID_PRINCIPAL_TYPES:
            raise ValueError("Invalid permission type.")

        if principal_type == "role":
            if principal_id not in self.SHARED_ROLES:
                raise ValueError(
                    "Only employee and viewer roles can receive "
                    "shared document access."
                )

            principal_id = str(principal_id)

        elif principal_type == "user":
            try:
                user_id = int(principal_id)
            except (TypeError, ValueError):
                raise ValueError("Invalid user ID.")

            user = self.get_user_by_id(user_id)

            if user is None:
                raise ValueError("Active user not found.")

            principal_id = str(user_id)

        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO document_permissions (
                    document_name,
                    principal_type,
                    principal_id,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    document_name,
                    principal_type,
                    principal_id,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def revoke_document_access(
        self,
        document_name,
        principal_type,
        principal_id,
    ):
        if principal_type not in self.VALID_PRINCIPAL_TYPES:
            raise ValueError("Invalid permission type.")

        if principal_type == "role":
            if principal_id not in self.SHARED_ROLES:
                raise ValueError("Invalid role.")

        elif principal_type == "user":
            try:
                principal_id = str(int(principal_id))
            except (TypeError, ValueError):
                raise ValueError("Invalid user ID.")

        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM document_permissions
                WHERE document_name = ?
                  AND principal_type = ?
                  AND principal_id = ?
                """,
                (
                    document_name,
                    principal_type,
                    principal_id,
                ),
            )

            return cursor.rowcount > 0

    def list_document_permissions(self, document_name):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    document_name,
                    principal_type,
                    principal_id,
                    created_at
                FROM document_permissions
                WHERE document_name = ?
                ORDER BY principal_type, principal_id
                """,
                (document_name,),
            ).fetchall()

        return [dict(row) for row in rows]

    # ==================================================
    # DOCUMENT VERSION MANAGEMENT
    # ==================================================


    def register_document_version(
        self,
        document_name,
        version_id,
        file_path,
        file_hash,
        file_size_bytes,
        chunks_count,
        uploaded_by=None,
    ):
        """
        Register a new document version and make it current.

        SQLite determines the version number inside a transaction.
        Qdrant indexing must succeed before calling this method.
        """

        document_name = str(document_name).strip()
        version_id = str(version_id).strip()

        if not document_name:
            raise ValueError("Document name cannot be empty.")

        if not version_id:
            raise ValueError("Version ID cannot be empty.")

        if not file_path:
            raise ValueError("Version file path cannot be empty.")

        if not file_hash:
            raise ValueError("File hash cannot be empty.")

        if file_size_bytes <= 0 or chunks_count <= 0:
            raise ValueError(
                "File size and chunk count must be positive."
            )

        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            connection.execute(
                """
                INSERT OR IGNORE INTO documents (
                    document_name,
                    current_version_id,
                    created_at,
                    updated_at
                )
                VALUES (?, NULL, ?, ?)
                """,
                (document_name, now, now),
            )

            existing = connection.execute(
                """
                SELECT COALESCE(MAX(version_number), 0) AS max_version
                FROM document_versions
                WHERE document_name = ?
                """,
                (document_name,),
            ).fetchone()

            version_number = existing["max_version"] + 1

            connection.execute(
                """
                INSERT INTO document_versions (
                    version_id,
                    document_name,
                    version_number,
                    file_path,
                    file_hash,
                    file_size_bytes,
                    chunks_count,
                    uploaded_by,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    document_name,
                    version_number,
                    str(file_path),
                    file_hash,
                    file_size_bytes,
                    chunks_count,
                    uploaded_by,
                    now,
                ),
            )

            connection.execute(
                """
                UPDATE documents
                SET current_version_id = ?,
                    updated_at = ?
                WHERE document_name = ?
                """,
                (version_id, now, document_name),
            )

        return self.get_document_version(version_id)


    def delete_document_version(self, version_id, previous_version_id=None):
        """Delete a document version and safely update the current version."""

        if not version_id:
            raise ValueError("version_id is required")

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")

            version = conn.execute(
                """
                SELECT document_name
                FROM document_versions
                WHERE version_id = ?
                """,
                (version_id,),
            ).fetchone()

            if version is None:
                return False

            document_name = version["document_name"]

            document = conn.execute(
                """
                SELECT current_version_id
                FROM documents
                WHERE document_name = ?
                """,
                (document_name,),
            ).fetchone()

            if document is None:
                return False

            current_version_id = document["current_version_id"]

            if current_version_id == version_id:
                replacement_id = None

                # Prefer restoring the version that was current before this upload.
                if previous_version_id:
                    previous = conn.execute(
                        """
                        SELECT version_id
                        FROM document_versions
                        WHERE version_id = ? AND document_name = ?
                        """,
                        (previous_version_id, document_name),
                    ).fetchone()

                    if previous:
                        replacement_id = previous["version_id"]

                # Otherwise, use the latest remaining version.
                if replacement_id is None:
                    latest = conn.execute(
                        """
                        SELECT version_id
                        FROM document_versions
                        WHERE document_name = ? AND version_id != ?
                        ORDER BY version_number DESC
                        LIMIT 1
                        """,
                        (document_name, version_id),
                    ).fetchone()

                    if latest:
                        replacement_id = latest["version_id"]

            else:
                replacement_id = current_version_id

            conn.execute(
                """
                DELETE FROM document_versions
                WHERE version_id = ?
                """,
                (version_id,),
            )

            remaining = conn.execute(
                """
                SELECT COUNT(*) AS total
                FROM document_versions
                WHERE document_name = ?
                """,
                (document_name,),
            ).fetchone()["total"]

            if remaining == 0:
                conn.execute(
                    "DELETE FROM documents WHERE document_name = ?",
                    (document_name,),
                )
            else:
                conn.execute(
                    """
                    UPDATE documents
                    SET current_version_id = ?, updated_at = ?
                    WHERE document_name = ?
                    """,
                    (
                        replacement_id,
                        datetime.now(timezone.utc).isoformat(),
                        document_name,
                    ),
                )

            return True


    def get_document_version(self, version_id):
        """Retrieve a specific version."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    v.*,
                    CASE
                        WHEN d.current_version_id = v.version_id
                        THEN 1
                        ELSE 0
                    END AS is_current
                FROM document_versions v
                JOIN documents d
                    ON d.document_name = v.document_name
                WHERE v.version_id = ?
                """,
                (str(version_id),),
            ).fetchone()

        return dict(row) if row else None

    def get_current_document_version(self, document_name):
        """Retrieve the current version of a logical document."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT v.*
                FROM documents d
                JOIN document_versions v
                    ON v.version_id = d.current_version_id
                WHERE d.document_name = ?
                """,
                (document_name,),
            ).fetchone()

        return dict(row) if row else None

    def list_document_versions(self, document_name):
        """Return version history, newest version first."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    v.*,
                    CASE
                        WHEN d.current_version_id = v.version_id
                        THEN 1
                        ELSE 0
                    END AS is_current
                FROM document_versions v
                JOIN documents d
                    ON d.document_name = v.document_name
                WHERE v.document_name = ?
                ORDER BY v.version_number DESC
                """,
                (document_name,),
            ).fetchall()

        return [dict(row) for row in rows]

    def list_versioned_documents(self):
        """List registered documents and their current versions."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    d.document_name,
                    d.created_at,
                    d.updated_at,
                    v.version_id,
                    v.version_number,
                    v.file_path,
                    v.file_hash,
                    v.file_size_bytes,
                    v.chunks_count,
                    v.uploaded_by,
                    v.created_at AS version_created_at
                FROM documents d
                LEFT JOIN document_versions v
                    ON v.version_id = d.current_version_id
                ORDER BY d.document_name ASC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    def get_current_version_ids(self, document_names=None):
        """
        Return current version IDs.

        None means all registered documents.
        An empty list means no accessible documents.
        """

        with self._connect() as connection:

            if document_names is None:
                rows = connection.execute(
                    """
                    SELECT current_version_id
                    FROM documents
                    WHERE current_version_id IS NOT NULL
                    """
                ).fetchall()

            else:
                names = list(document_names)

                if not names:
                    return []

                placeholders = ",".join("?" for _ in names)

                rows = connection.execute(
                    f"""
                    SELECT current_version_id
                    FROM documents
                    WHERE document_name IN ({placeholders})
                    AND current_version_id IS NOT NULL
                    """,
                    names,
                ).fetchall()

        return [row["current_version_id"] for row in rows]

    def restore_document_version(self, document_name, version_id):
        """
        Restore an existing version by changing the current pointer.
        No version history or Qdrant points are deleted.
        """

        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            version = connection.execute(
                """
                SELECT version_id
                FROM document_versions
                WHERE document_name = ?
                AND version_id = ?
                """,
                (document_name, str(version_id)),
            ).fetchone()

            if version is None:
                raise ValueError(
                    "The requested version does not belong "
                    "to this document."
                )

            cursor = connection.execute(
                """
                UPDATE documents
                SET current_version_id = ?,
                    updated_at = ?
                WHERE document_name = ?
                """,
                (
                    str(version_id),
                    now,
                    document_name,
                ),
            )

            if cursor.rowcount == 0:
                raise ValueError("Document not found.")

        return self.get_current_document_version(document_name)


    def document_has_versions(self, document_name):
        """Check whether a document has registered versions."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM document_versions
                WHERE document_name = ?
                LIMIT 1
                """,
                (document_name,),
            ).fetchone()

        return row is not None

    # ==================================================
    # AUDIT LOGGING
    # ==================================================

    def log_audit_event(
        self,
        action,
        actor_user_id=None,
        actor_username=None,
        resource_type=None,
        resource_name=None,
        details=None,
        ip_address=None,
    ):
        """Record an application event without storing secrets."""

        if not action or not isinstance(action, str):
            raise ValueError("Audit action is required.")

        details_json = json.dumps(
            details or {},
            ensure_ascii=False,
            default=str,
        )

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO audit_logs (
                    actor_user_id,
                    actor_username,
                    action,
                    resource_type,
                    resource_name,
                    details_json,
                    ip_address,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    actor_user_id,
                    actor_username,
                    action,
                    resource_type,
                    resource_name,
                    details_json,
                    ip_address,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def list_audit_logs(self, limit=100, offset=0):
        """Return recent audit events, newest first."""

        if not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("Limit must be between 1 and 500.")

        if not isinstance(offset, int) or offset < 0:
            raise ValueError("Offset cannot be negative.")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM audit_logs
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

        results = []

        for row in rows:
            item = dict(row)

            try:
                item["details"] = json.loads(
                    item.pop("details_json")
                )
            except (TypeError, json.JSONDecodeError):
                item["details"] = {}

            results.append(item)

        return results
