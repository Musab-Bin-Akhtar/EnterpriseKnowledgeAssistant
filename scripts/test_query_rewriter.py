
from app.services.query_rewriter import QueryRewriter


def main():
    print("\n========== GEMINI QUERY REWRITING TEST ==========\n")

    rewriter = QueryRewriter()

    test_questions = [
        "How many days off can I get?",
        "Who approves employee leave?",
        "What happens if I am late to work?",
        "How are company documents reviewed and archived?",
    ]

    try:
        for index, question in enumerate(test_questions, start=1):
            print(f"\nTest {index}")
            print(f"Original question: {question}")

            rewritten_query = rewriter.rewrite_query(question)

            print(f"Rewritten query:   {rewritten_query}")

    finally:
        rewriter.close()

    print("\nQuery rewriting tests completed.")


if __name__ == "__main__":
    main()
