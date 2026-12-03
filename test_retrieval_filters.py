
from app.services.retrieval_service import RetrievalService


class DummyVectorStore:
    client = None
    collection_name = "test"


class DummyEmbeddingService:
    pass


retrieval = RetrievalService(
    DummyVectorStore(),
    DummyEmbeddingService(),
)

# Test 1: No filter should remain unrestricted.
assert retrieval._build_filter(None) is None

# Test 2: A valid version filter should be accepted.
valid_filter = retrieval._build_filter({
    "version_id": ["test-version-1"]
})
assert valid_filter is not None

# Test 3: An empty version list must be rejected.
try:
    retrieval._build_filter({"version_id": []})
    raise AssertionError("Empty version filter was not rejected.")
except ValueError:
    pass

# Test 4: An empty source list must be rejected.
try:
    retrieval._build_filter({"source": []})
    raise AssertionError("Empty source filter was not rejected.")
except ValueError:
    pass

# Test 5: None values must be rejected.
try:
    retrieval._build_filter({"version_id": None})
    raise AssertionError("None filter value was not rejected.")
except ValueError:
    pass

print("All 5 retrieval filter tests passed.")
