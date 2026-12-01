
from dotenv import load_dotenv

load_dotenv()

from app.services.auth_service import AuthService

auth = AuthService()
connection = auth._connect()

print("DATABASE TABLES:")

tables = connection.execute(
    """
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    ORDER BY name
    """
).fetchall()

for table in tables:
    print("-", table["name"])

print("\nDOCUMENT TABLE SCHEMAS:")

for table in ("documents", "document_versions"):
    exists = connection.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        """,
        (table,),
    ).fetchone()

    if exists:
        columns = connection.execute(
            f"PRAGMA table_info({table})"
        ).fetchall()

        print(f"\n{table}:")
        for column in columns:
            print(dict(column))
    else:
        print(f"\n{table}: not created yet")

connection.close()

print("\nEXISTING VERSION REGISTRY:")

if hasattr(auth, "list_versioned_documents"):
    print(auth.list_versioned_documents())
else:
    print("Version registry method not implemented yet.")
