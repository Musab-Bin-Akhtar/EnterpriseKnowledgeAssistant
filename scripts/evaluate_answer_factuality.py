
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# ============================================================
# CONFIGURATION
# ============================================================

REPORT_PATH = Path("data/answer_evaluation_results.json")
OUTPUT_PATH = Path("data/answer_factuality_results.json")

SKIPPED_QUESTION_IDS = {"A008"}


# ============================================================
# GEMINI INITIALIZATION
# ============================================================

def initialize_gemini():
    """Initialize Gemini client using environment configuration."""

    load_dotenv(override=True)

    api_key = os.getenv("GEMINI_API_KEY")

    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite",
    )

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing from .env"
        )

    client = genai.Client(api_key=api_key)

    return client, model


# ============================================================
# LOAD EVALUATION RESULTS
# ============================================================

def load_results():
    """Load answer-generation evaluation results."""

    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {REPORT_PATH}"
        )

    with REPORT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    results = report.get("results", [])

    if not results:
        raise ValueError(
            "No question results found in evaluation report."
        )

    active_results = [
        item
        for item in results
        if item.get("id") not in SKIPPED_QUESTION_IDS
        and "error" not in item
    ]

    print("\nLoading answer-generation results...")
    print(f"Total recorded results: {len(results)}")
    print(f"Excluded question IDs: {sorted(SKIPPED_QUESTION_IDS)}")
    print(f"Questions for factual evaluation: {len(active_results)}")

    return active_results


# ============================================================
# PARSE GEMINI JSON
# ============================================================

def parse_json_response(response_text):
    """Extract a JSON object from Gemini's response."""

    if not response_text:
        raise ValueError(
            "Gemini returned an empty evaluation."
        )

    cleaned = response_text.strip()

    # Remove optional Markdown code fences.
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "", 1)
        cleaned = cleaned.replace("```", "", 1).strip()

        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

    # Extract the first JSON object.
    start = cleaned.find("{")

    if start == -1:
        raise ValueError(
            "No JSON object found in Gemini response."
        )

    parsed, _ = json.JSONDecoder().raw_decode(
        cleaned[start:]
    )

    if not isinstance(parsed, dict):
        raise ValueError(
            "Gemini evaluation must be a JSON object."
        )

    return parsed


# ============================================================
# EVALUATE FACTUAL COVERAGE
# ============================================================

def evaluate_facts(client, model, item):
    """Evaluate whether the generated answer covers expected facts."""

    question_id = item["id"]
    question = item["question"]
    answer = item.get("answer", "")
    expected_facts = item.get("expected_facts", [])

    if not expected_facts:
        return {
            "id": question_id,
            "question": question,
            "status": "not_applicable",
            "expected_fact_count": 0,
            "covered_fact_count": 0,
            "fact_coverage": None,
            "covered_facts": [],
            "missing_facts": [],
            "manual_review_required": True,
            "note": "No expected facts were defined.",
        }

    if not answer.strip():
        return {
            "id": question_id,
            "question": question,
            "status": "evaluation_failed",
            "expected_fact_count": len(expected_facts),
            "covered_fact_count": 0,
            "fact_coverage": 0.0,
            "covered_facts": [],
            "missing_facts": expected_facts,
            "manual_review_required": True,
            "error": "Generated answer is empty.",
        }

    prompt = f"""
You are evaluating the factual completeness of an
Enterprise Knowledge Assistant's generated answer.

Compare the generated answer against the expected facts.

EMPLOYEE QUESTION:
{question}

EXPECTED FACTS:
{json.dumps(expected_facts, ensure_ascii=False, indent=2)}

GENERATED ANSWER:
{answer}

EVALUATION RULES:

1. Evaluate every expected fact independently.
2. A fact is covered only if the answer clearly communicates
   its meaning.
3. Accept equivalent wording and accurate paraphrasing.
4. Do not consider a fact covered merely because the answer
   discusses a related topic.
5. Do not assume missing information.
6. If an answer gives conflicting values, count each expected
   value as covered only if it explicitly identifies the
   corresponding source or policy.
7. Do not use outside knowledge.
8. Do not mark a fact covered if the answer contradicts it.
9. Do not evaluate citation correctness or source grounding
   in this task.

Return ONLY a valid JSON object using this exact structure:

{{
    "covered_facts": [
        "exact expected fact copied here"
    ],
    "missing_facts": [
        "exact expected fact copied here"
    ],
    "explanation": "Brief explanation of the evaluation."
}}

Every expected fact must appear in exactly one of the two lists.
Do not add facts that were not in the expected facts.
"""

    response = client.interactions.create(
        model=model,
        input=prompt,
    )

    evaluation = parse_json_response(
        response.output_text
    )

    covered = evaluation.get("covered_facts", [])
    missing = evaluation.get("missing_facts", [])

    if not isinstance(covered, list):
        raise ValueError(
            "Invalid covered_facts format."
        )

    if not isinstance(missing, list):
        raise ValueError(
            "Invalid missing_facts format."
        )

    # Validate that Gemini only returned expected facts.
    expected_set = set(expected_facts)

    covered = [
        fact for fact in covered
        if fact in expected_set
    ]

    missing = [
        fact for fact in missing
        if fact in expected_set
    ]

    # Ensure no expected fact disappears from the evaluation.
    evaluated_set = set(covered) | set(missing)

    for fact in expected_facts:
        if fact not in evaluated_set:
            missing.append(fact)

    # Remove accidental duplicates.
    covered = list(dict.fromkeys(covered))
    missing = list(dict.fromkeys(missing))

    coverage = len(covered) / len(expected_facts)

    return {
        "id": question_id,
        "question": question,
        "status": "evaluated",
        "expected_fact_count": len(expected_facts),
        "covered_fact_count": len(covered),
        "fact_coverage": coverage,
        "covered_facts": covered,
        "missing_facts": missing,
        "explanation": evaluation.get(
            "explanation",
            "",
        ),
        "manual_review_required": True,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    client = None
    evaluations = []

    try:

        # Load existing answer-generation report.
        items = load_results()

        # Initialize Gemini.
        print("\nInitializing Gemini evaluator...")

        client, model = initialize_gemini()

        print(f"Gemini model: {model}")

        # Evaluate every answer.
        for item in items:

            question_id = item["id"]

            print("\n" + "=" * 65)
            print(f"Evaluating factual coverage: {question_id}")
            print("=" * 65)

            try:

                result = evaluate_facts(
                    client=client,
                    model=model,
                    item=item,
                )

                evaluations.append(result)

                if result["fact_coverage"] is not None:
                    print(
                        f"Fact coverage: "
                        f"{result['fact_coverage']:.2%}"
                    )
                else:
                    print("Fact coverage: N/A")

                print(
                    f"Covered facts: "
                    f"{result['covered_fact_count']}/"
                    f"{result['expected_fact_count']}"
                )

                if result["missing_facts"]:
                    print("Missing facts:")

                    for fact in result["missing_facts"]:
                        print(f"  - {fact}")

                if result.get("explanation"):
                    print(
                        f"Explanation: {result['explanation']}"
                    )

            except Exception as error:

                print(
                    f"Evaluation failed for "
                    f"{question_id}: {error}"
                )

                evaluations.append({
                    "id": question_id,
                    "question": item["question"],
                    "status": "evaluation_failed",
                    "error": str(error),
                    "manual_review_required": True,
                })

        # Calculate aggregate metrics.
        successful = [
            item
            for item in evaluations
            if item["status"] == "evaluated"
            and item["fact_coverage"] is not None
        ]

        failed = [
            item
            for item in evaluations
            if item["status"] == "evaluation_failed"
        ]

        not_applicable = [
            item
            for item in evaluations
            if item["status"] == "not_applicable"
        ]

        coverage_values = [
            item["fact_coverage"]
            for item in successful
        ]

        average_coverage = (
            sum(coverage_values) / len(coverage_values)
            if coverage_values
            else None
        )

        # Create report.
        report = {
            "evaluation_type": "factual_answer_coverage",
            "model": model,
            "total_questions": len(items),
            "successfully_evaluated": len(successful),
            "failed_evaluations": len(failed),
            "not_applicable": len(not_applicable),
            "excluded_question_ids": sorted(
                SKIPPED_QUESTION_IDS
            ),
            "average_fact_coverage": average_coverage,
            "results": evaluations,
            "evaluation_limitations": [
                "Gemini is used as an automated evaluator.",
                "Fact coverage measures inclusion of expected facts, "
                "not independent factual truth.",
                "Citation semantic grounding is not evaluated here.",
                "Manual review is still required."
            ],
        }

        # Save report.
        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with OUTPUT_PATH.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        # Print summary.
        print("\n\n" + "=" * 65)
        print("FINAL FACTUAL ACCURACY EVALUATION")
        print("=" * 65)

        print(
            f"Total questions: {len(items)}"
        )

        print(
            f"Successfully evaluated: {len(successful)}"
        )

        print(
            f"Failed evaluations: {len(failed)}"
        )

        print(
            f"Not applicable: {len(not_applicable)}"
        )

        if average_coverage is not None:
            print(
                f"Average fact coverage: "
                f"{average_coverage:.2%}"
            )
        else:
            print(
                "Average fact coverage: N/A"
            )

        print(
            "\nReport saved to:"
        )

        print(OUTPUT_PATH)

        print(
            "\nFactual evaluation completed."
        )

    finally:

        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
