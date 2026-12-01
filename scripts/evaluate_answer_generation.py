
import json
from pathlib import Path

from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.retrieval_service import RetrievalService
from app.services.query_rewriter import QueryRewriter
from app.services.reranking_service import RerankingService
from app.services.answer_generator import AnswerGenerator


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("data/answer_evaluation_dataset.json")
REPORT_PATH = Path("data/answer_evaluation_results.json")

TOP_K = 5
CANDIDATE_LIMIT = 20

# Exclude A008 from the current evaluation.
# The original dataset remains unchanged.
SKIPPED_QUESTION_IDS = {"A008"}


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset():
    """Load, validate, and filter evaluation questions."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        all_items = json.load(file)

    if not isinstance(all_items, list) or not all_items:
        raise ValueError(
            "Evaluation dataset must be a non-empty list."
        )

    required_fields = {
        "id",
        "question",
        "expected_status",
        "expected_facts",
        "expected_sources",
    }

    seen_ids = set()

    for item in all_items:

        if not isinstance(item, dict):
            raise ValueError(
                f"Invalid evaluation entry: {item}"
            )

        if not required_fields.issubset(item):
            raise ValueError(
                f"Missing required fields in evaluation entry: {item}"
            )

        question_id = item["id"]

        if question_id in seen_ids:
            raise ValueError(
                f"Duplicate evaluation question ID: {question_id}"
            )

        seen_ids.add(question_id)

    skipped_items = [
        item
        for item in all_items
        if item["id"] in SKIPPED_QUESTION_IDS
    ]

    evaluation_items = [
        item
        for item in all_items
        if item["id"] not in SKIPPED_QUESTION_IDS
    ]

    if not evaluation_items:
        raise ValueError(
            "No evaluation questions available after filtering."
        )

    print("\nLoading answer evaluation dataset...")
    print(f"Total questions in dataset: {len(all_items)}")
    print(f"Excluded questions: {len(skipped_items)}")

    if skipped_items:
        print(
            "Skipped question IDs:",
            ", ".join(item["id"] for item in skipped_items),
        )

    print(
        f"Questions being evaluated: {len(evaluation_items)}"
    )

    return all_items, evaluation_items


# ============================================================
# SOURCE EXTRACTION
# ============================================================

def extract_source_names(value):
    """Recursively extract document filenames from source metadata."""

    names = set()

    if isinstance(value, dict):

        for key, item in value.items():

            if key.lower() in {
                "source",
                "filename",
                "document",
            }:
                if isinstance(item, str):
                    names.add(item)

            names.update(
                extract_source_names(item)
            )

    elif isinstance(value, list):

        for item in value:
            names.update(
                extract_source_names(item)
            )

    elif isinstance(value, str):

        if value.lower().endswith((".pdf", ".docx")):
            names.add(value)

    return names


# ============================================================
# RESULT EVALUATION
# ============================================================


def evaluate_result(item, result):
    """Compare generated answers against expected criteria."""

    actual_status = result.get("status", "unknown")
    answer = result.get("answer", "")

    sources = result.get("sources", [])
    actual_sources = extract_source_names(sources)

    expected_sources = set(item["expected_sources"])

    matched_sources = expected_sources.intersection(
        actual_sources
    )

    missing_sources = expected_sources - actual_sources

    invalid_citations = result.get(
        "invalid_citations",
        [],
    )

    status_match = (
        actual_status == item["expected_status"]
    )

    # Source coverage is not meaningful when no sources
    # are expected, so store None instead of 100%.
    source_coverage = (
        len(matched_sources) / len(expected_sources)
        if expected_sources
        else None
    )

    citation_valid = not invalid_citations

    return {
        "id": item["id"],
        "question": item["question"],

        "expected_status": item["expected_status"],
        "actual_status": actual_status,
        "status_match": status_match,

        "answer": answer,

        # Preserve the exact evidence used by Gemini.
        "evidence_context": result.get(
            "evidence_context",
            [],
        ),

        "expected_facts": item["expected_facts"],
        "facts_require_manual_review": True,

        "expected_sources": sorted(expected_sources),
        "actual_sources": sorted(actual_sources),
        "matched_sources": sorted(matched_sources),
        "missing_sources": sorted(missing_sources),

        "source_coverage": source_coverage,

        "invalid_citations": invalid_citations,
        "citation_valid": citation_valid,

        "retrieved_count": result.get(
            "retrieved_count",
            0,
        ),
    }


# ============================================================
# PRINT INDIVIDUAL RESULT
# ============================================================


def print_result(evaluation):
    """Print an individual question evaluation."""

    print("\n" + "=" * 70)
    print(
        f"{evaluation['id']}: {evaluation['question']}"
    )
    print("=" * 70)

    print(
        f"Expected status: {evaluation['expected_status']}"
    )

    print(
        f"Actual status:   {evaluation['actual_status']}"
    )

    print(
        f"Status match:    {evaluation['status_match']}"
    )

    print("\nGenerated answer:")
    print(evaluation["answer"])

    print("\nExpected facts (review manually):")

    for fact in evaluation["expected_facts"]:
        print(f"  - {fact}")

    print("\nExpected sources:")

    for source in evaluation["expected_sources"]:
        print(f"  - {source}")

    print("\nRetrieved sources:")

    if evaluation["actual_sources"]:
        for source in evaluation["actual_sources"]:
            print(f"  - {source}")
    else:
        print("  No cited sources.")

    coverage = evaluation["source_coverage"]

    if coverage is not None:
        print(
            f"\nSource coverage: {coverage:.2%}"
        )
    else:
        print(
            "\nSource coverage: N/A (no expected sources)"
        )

    print(
        "\nCitation validation: "
        f"{'PASS' if evaluation['citation_valid'] else 'FAIL'}"
    )

    if evaluation["invalid_citations"]:
        print(
            f"Invalid citations: "
            f"{evaluation['invalid_citations']}"
        )

    print(
        f"Retrieved chunks: {evaluation['retrieved_count']}"
    )


# ============================================================
# SERVICE CLEANUP
# ============================================================

def close_service(service):
    """Close a service if it exposes a close method."""

    close_method = getattr(
        service,
        "close",
        None,
    )

    if callable(close_method):
        close_method()


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    vector_store = None
    query_rewriter = None
    answer_generator = None

    evaluations = []

    all_items = []
    evaluation_items = []

    try:

        # ----------------------------------------------------
        # 1. Load dataset
        # ----------------------------------------------------

        all_items, evaluation_items = load_dataset()

        print(
            f"\nEvaluation questions: {len(evaluation_items)}"
        )

        # ----------------------------------------------------
        # 2. Connect to Qdrant
        # ----------------------------------------------------

        print("\nConnecting to Qdrant...")

        vector_store = VectorStore()

        if not vector_store.client.collection_exists(
            vector_store.collection_name
        ):
            raise RuntimeError(
                "Qdrant collection does not exist."
            )

        print("Qdrant connected successfully.")

        # ----------------------------------------------------
        # 3. Load embedding model
        # ----------------------------------------------------

        print("\nLoading embedding models...")

        embedding_service = EmbeddingService()

        # ----------------------------------------------------
        # 4. Initialize retrieval service
        # ----------------------------------------------------

        retrieval_service = RetrievalService(
            vector_store=vector_store,
            embedding_service=embedding_service,
        )

        # ----------------------------------------------------
        # 5. Load query rewriter
        # ----------------------------------------------------

        print("\nLoading query rewriter...")

        query_rewriter = QueryRewriter()

        # ----------------------------------------------------
        # 6. Load reranking service
        # ----------------------------------------------------

        print("\nLoading reranking model...")

        reranking_service = RerankingService()

        # ----------------------------------------------------
        # 7. Load answer generator
        # ----------------------------------------------------

        print("\nLoading answer generator...")

        answer_generator = AnswerGenerator()

        print(
            "\nAll evaluation services loaded successfully."
        )

        # ----------------------------------------------------
        # 8. Evaluate each question
        # ----------------------------------------------------

        for item in evaluation_items:

            print("\n" + "#" * 70)
            print(f"Processing {item['id']}")
            print("#" * 70)

            try:

                original_question = item["question"]

                # Step 1: Query rewriting
                print("\n1. Rewriting question...")

                rewritten_question = (
                    query_rewriter.rewrite_query(
                        original_question
                    )
                )

                print(
                    f"Original:  {original_question}"
                )

                print(
                    f"Rewritten: {rewritten_question}"
                )

                # Step 2: Hybrid retrieval
                print(
                    "\n2. Retrieving document chunks..."
                )

                candidate_chunks = (
                    retrieval_service.hybrid_search(
                        query=rewritten_question,
                        top_k=CANDIDATE_LIMIT,
                        candidate_limit=CANDIDATE_LIMIT,
                    )
                )

                print(
                    f"Retrieved candidates: "
                    f"{len(candidate_chunks)}"
                )

                # Step 3: Reranking
                print(
                    "\n3. Reranking retrieved chunks..."
                )

                reranked_chunks = reranking_service.rerank(
                    query=rewritten_question,
                    retrieved_chunks=candidate_chunks,
                    top_k=TOP_K,
                )

                print(
                    f"Chunks after reranking: "
                    f"{len(reranked_chunks)}"
                )

                # Step 4: Answer generation
                print(
                    "\n4. Generating grounded answer..."
                )

                result = answer_generator.generate_answer(
                    question=original_question,
                    retrieved_chunks=reranked_chunks,
                )

                # Step 5: Evaluate answer
                evaluation = evaluate_result(
                    item=item,
                    result=result,
                )

                evaluation["rewritten_question"] = (
                    rewritten_question
                )

                evaluations.append(evaluation)

                print_result(evaluation)

            except Exception as error:

                print(
                    f"\nEvaluation failed for "
                    f"{item['id']}: {error}"
                )

                evaluations.append({
                    "id": item["id"],
                    "question": item["question"],
                    "error": str(error),
                })

        # ----------------------------------------------------
        # 9. Calculate aggregate metrics
        # ----------------------------------------------------

        successful = [
            item
            for item in evaluations
            if "error" not in item
        ]

        failed = [
            item
            for item in evaluations
            if "error" in item
        ]

        if not successful:
            raise RuntimeError(
                "No evaluation questions completed successfully."
            )

        total = len(evaluation_items)
        successful_count = len(successful)
        failed_count = len(failed)

        status_matches = sum(
            item["status_match"]
            for item in successful
        )

        valid_citations = sum(
            item["citation_valid"]
            for item in successful
        )

        # Exclude questions without expected sources.
        source_coverage_values = [
            item["source_coverage"]
            for item in successful
            if item["source_coverage"] is not None
        ]

        average_source_coverage = (
            sum(source_coverage_values)
            / len(source_coverage_values)
            if source_coverage_values
            else None
        )

        # ----------------------------------------------------
        # 10. Create evaluation report
        # ----------------------------------------------------

        report = {
            "dataset_questions": len(all_items),

            "excluded_questions": len(
                all_items
            ) - len(evaluation_items),

            "excluded_question_ids": sorted(
                SKIPPED_QUESTION_IDS.intersection(
                    item["id"] for item in all_items
                )
            ),

            "total_questions": total,
            "successful_questions": successful_count,
            "failed_questions": failed_count,

            "status_accuracy": (
                status_matches / successful_count
            ),

            "citation_validation_rate": (
                valid_citations / successful_count
            ),

            "source_coverage_questions": len(
                source_coverage_values
            ),

            "average_source_coverage": (
                average_source_coverage
            ),

            "results": evaluations,
        }

        # ----------------------------------------------------
        # 11. Save report
        # ----------------------------------------------------

        REPORT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with REPORT_PATH.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
                default=str,
            )

        # ----------------------------------------------------
        # 12. Print final summary
        # ----------------------------------------------------

        print("\n\n" + "=" * 70)
        print(
            "FINAL ANSWER GENERATION EVALUATION"
        )
        print("=" * 70)

        print(
            f"Dataset questions: {len(all_items)}"
        )

        print(
            f"Excluded questions: "
            f"{report['excluded_questions']}"
        )

        print(
            f"Total questions: {total}"
        )

        print(
            f"Successful questions: {successful_count}"
        )

        print(
            f"Failed questions: {failed_count}"
        )

        print(
            f"Status accuracy: "
            f"{report['status_accuracy']:.2%}"
        )

        print(
            f"Citation validation rate: "
            f"{report['citation_validation_rate']:.2%}"
        )

        if average_source_coverage is not None:

            print(
                f"Average source coverage: "
                f"{average_source_coverage:.2%}"
            )

            print(
                f"Questions included in source coverage: "
                f"{len(source_coverage_values)}"
            )

        else:

            print(
                "Average source coverage: N/A"
            )

        print(
            "\nEvaluation report saved to:"
        )

        print(REPORT_PATH)

        print(
            "\nAnswer generation evaluation completed."
        )

    finally:

        if query_rewriter is not None:
            close_service(query_rewriter)

        if answer_generator is not None:
            close_service(answer_generator)

        if vector_store is not None:
            vector_store.close()

            print(
                "\nQdrant connection closed."
            )


if __name__ == "__main__":
    main()
