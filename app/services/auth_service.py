
import hashlib
import hmac
import os
import secrets
import sqlite3

from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt


class AuthService:
    """Manage users, authentication, JWT tokens and document permissions."""

    VALID_ROLES = {"admin", "employee", "viewer"}
    VALID_PRINCIPAL_TYPES = {"role", "user"}
    SHARED_ROLES = {"employee", "viewer"}

    def __init__(self, database_path="data/users.db"):
        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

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
        """Create authentication and document permission tables."""

        with self._connect() as connection:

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

    # ==================================================
    # PASSWORD HASHING
    # ==================================================

    @staticmethod
    def _hash_password(password, salt):
        """Hash a password using scrypt."""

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
        """Create the initial administrator if it does not exist."""

        username = os.getenv(
            "ADMIN_USERNAME",
            "",
        ).strip()

        password = os.getenv(
            "ADMIN_PASSWORD",
            "",
        )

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

            password_hash = self._hash_password(
                password,
                salt,
            )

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
        """Return user information without password credentials."""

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
        """Verify username and password."""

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
            return None

        salt = bytes.fromhex(
            row["password_salt"]
        )

        expected_hash = bytes.fromhex(
            row["password_hash"]
        )

        actual_hash = self._hash_password(
            password,
            salt,
        )

        if not hmac.compare_digest(
            actual_hash,
            expected_hash,
        ):
            return None

        return self._public_user(row)

    # ==================================================
    # JWT TOKEN MANAGEMENT
    # ==================================================

    def create_access_token(self, user):
        """Generate a signed JWT access token."""

        now = datetime.now(timezone.utc)

        payload = {
            "sub": str(user["id"]),
            "username": user["username"],
            "role": user["role"],
            "iat": now,
            "exp": now + timedelta(
                minutes=self.expire_minutes
            ),
        }

        return jwt.encode(
            payload,
            self.secret_key,
            algorithm="HS256",
        )

    def decode_access_token(self, token):
        """Validate and decode a JWT access token."""

        return jwt.decode(
            token,
            self.secret_key,
            algorithms=["HS256"],
        )

    # ==================================================
    # USER MANAGEMENT
    # ==================================================

    def get_user_by_id(self, user_id):
        """Retrieve an active user by ID."""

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
        """Create an employee, viewer or administrator account."""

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

        password_hash = self._hash_password(
            password,
            salt,
        )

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
            raise ValueError(
                "This username already exists."
            )

        return self.get_user_by_id(user_id)

    def list_users(self):
        """Return all registered users."""

        with self._connect() as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM users
                ORDER BY id ASC
                """
            ).fetchall()

        return [
            self._public_user(row)
            for row in rows
        ]

    def deactivate_user(self, user_id):
        """Deactivate a non-administrator account."""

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
        Return documents accessible to a user.

        Returns:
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

        return [
            row["document_name"]
            for row in rows
        ]

    # ==================================================
    # GRANT DOCUMENT PERMISSIONS
    # ==================================================

    def grant_document_access(
        self,
        document_name,
        principal_type,
        principal_id,
    ):
        """Grant document access to a role or individual user."""

        document_name = document_name.strip()

        if not document_name:
            raise ValueError(
                "Document name cannot be empty."
            )

        if principal_type not in self.VALID_PRINCIPAL_TYPES:
            raise ValueError(
                "Invalid permission type."
            )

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
                raise ValueError(
                    "Invalid user ID."
                )

            user = self.get_user_by_id(user_id)

            if user is None:
                raise ValueError(
                    "Active user not found."
                )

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

    # ==================================================
    # REVOKE DOCUMENT PERMISSIONS
    # ==================================================

    def revoke_document_access(
        self,
        document_name,
        principal_type,
        principal_id,
    ):
        """Revoke an existing document permission."""

        if principal_type not in self.VALID_PRINCIPAL_TYPES:
            raise ValueError(
                "Invalid permission type."
            )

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

    # ==================================================
    # LIST DOCUMENT PERMISSIONS
    # ==================================================

    def list_document_permissions(self, document_name):
        """List all permissions assigned to a document."""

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

        return [
            dict(row)
            for row in rows
        ]
