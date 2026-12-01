
from app.services.reranking_service import RerankingService


def main():
    question = "What is the company's employee leave policy?"

    sample_chunks = [
        {
            "id": "1",
            "text": (
                "Employees can request annual leave through "
                "their department manager. Leave requests must "
                "be submitted for approval."
            ),
            "metadata": {"source": "HR Policy.pdf", "page": 1},
            "score": 0.70,
        },
        {
            "id": "2",
            "text": (
                "The company reviews and archives documents "
                "according to its document management SOP."
            ),
            "metadata": {"source": "Company SOP.pdf", "page": 2},
            "score": 0.85,
        },
        {
            "id": "3",
            "text": (
                "Employees are entitled to annual leave and "
                "sick leave according to the company's HR policy. "
                "Leave approval is handled by the relevant manager."
            ),
            "metadata": {"source": "HR Leave Policy.pdf", "page": 1},
            "score": 0.65,
        },
    ]

    reranker = RerankingService()

    results = reranker.rerank(
        query=question,
        retrieved_chunks=sample_chunks,
        top_k=3,
    )

    print("\n========== RERANKING RESULTS ==========")

    for index, chunk in enumerate(results, start=1):
        print(f"\nRank: {index}")
        print(f"Rerank score: {chunk['rerank_score']:.4f}")
        print(f"Source: {chunk['metadata']['source']}")
        print(f"Text: {chunk['text']}")

    assert len(results) == 3
    assert all("rerank_score" in chunk for chunk in results)

    scores = [chunk["rerank_score"] for chunk in results]
    assert scores == sorted(scores, reverse=True)

    print("\nReranking test passed successfully.")


if __name__ == "__main__":
    main()
