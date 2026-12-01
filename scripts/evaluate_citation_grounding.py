
import json
import os
import re

from pathlib import Path
from dotenv import load_dotenv
from google import genai


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_FILE = (
    BASE_DIR
    / "data"
    / "answer_evaluation_results.json"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "citation_grounding_results.json"
)

SKIPPED_QUESTION_IDS = {"A008"}

VALID_ASSESSMENTS = {
    "supported",
    "partially_supported",
    "unsupported",
    "uncited",
}


# ============================================================
# GEMINI CLIENT
# ============================================================

def create_gemini_client():
    """Initialize Gemini using the project environment variables."""

    load_dotenv(
        dotenv_path=BASE_DIR / ".env",
        override=True,
    )

    api_key = os.getenv("GEMINI_API_KEY")

    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite",
    )

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing from the project .env file."
        )

    client = genai.Client(api_key=api_key)

    return client, model


# ============================================================
# LOAD EVALUATION RESULTS
# ============================================================

def load_evaluation_results():
    """Load answer-generation results."""

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {RESULTS_FILE}"
        )

    with open(
        RESULTS_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    # Support either a direct list or a dictionary containing results.
    if isinstance(data, list):
        results = data

    elif isinstance(data, dict):
        results = data.get("results", [])

    else:
        raise ValueError(
            "Unexpected answer evaluation results format."
        )

    if not isinstance(results, list):
        raise ValueError(
            "The results field must contain a list."
        )

    active_results = [
        item
        for item in results
        if item.get("id") not in SKIPPED_QUESTION_IDS
    ]

    return active_results


# ============================================================
# JSON RESPONSE PARSING
# ============================================================

def parse_json_response(response_text):
    """Parse JSON returned by Gemini, including fenced responses."""

    if not response_text:
        raise ValueError(
            "Gemini returned an empty evaluation response."
        )

    cleaned = response_text.strip()

    # Remove optional Markdown JSON fences.
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    try:
        return json.loads(cleaned)

    except json.JSONDecodeError:
        # Try extracting the first complete JSON object.
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                "Gemini response did not contain valid JSON."
            )

        return json.loads(
            cleaned[start:end + 1]
        )


# ============================================================
# EVIDENCE VALIDATION
# ============================================================

def validate_evidence_context(evidence_context):
    """Validate the saved evidence and build a reference lookup."""

    if not isinstance(evidence_context, list):
        raise ValueError(
            "evidence_context must be a list."
        )

    evidence_map = {}

    for evidence in evidence_context:
        if not isinstance(evidence, dict):
            continue

        reference = evidence.get("reference")
        text = evidence.get("text", "")

        if not reference or not isinstance(text, str):
            continue

        if not text.strip():
            continue

        evidence_map[reference] = evidence

    return evidence_map


# ============================================================
# GEMINI CLAIM EVALUATION
# ============================================================

def evaluate_claims_with_gemini(
    client,
    model,
    question,
    answer,
    evidence_context,
):
    """
    Evaluate factual claims against the exact evidence
    originally supplied to the answer generator.
    """

    evidence_map = validate_evidence_context(
        evidence_context
    )

    if not evidence_map:
        return {
            "claims": [],
            "error": "No valid saved evidence was available.",
        }

    evidence_json = json.dumps(
        evidence_context,
        ensure_ascii=False,
        indent=2,
    )

    prompt = f"""
You are an independent citation-grounding evaluator
for an Enterprise Knowledge Assistant.

Your task is to evaluate factual claims in a generated answer
against the EXACT document evidence supplied below.

IMPORTANT:
Do not retrieve documents.
Do not use outside knowledge.
Do not assume that a statement is correct merely because it sounds reasonable.

QUESTION:
{question}

GENERATED ANSWER:
{answer}

EXACT EVIDENCE PROVIDED TO THE ANSWER GENERATOR:
{evidence_json}

EVALUATION INSTRUCTIONS:

1. Identify each meaningful factual claim in the generated answer.

2. Ignore:
   - Greetings.
   - Conversational filler.
   - Opinions without factual content.
   - Purely stylistic sentences.
   - Citation labels themselves.

3. For each factual claim, identify the citation references
   attached to that claim in the generated answer.

4. Evaluate the claim ONLY against the evidence associated
   with those citation references.

5. Use these classifications:

   supported:
   The cited evidence directly and sufficiently supports
   the complete factual claim.

   partially_supported:
   The cited evidence supports some, but not all,
   of the factual claim.

   unsupported:
   The cited evidence does not support the claim,
   contradicts it, or does not establish the stated fact.

   uncited:
   The factual claim has no citation attached to it.

6. A claim supported by a document must not automatically
   be classified as supported if the answer does not cite
   that document.

7. If multiple documents disagree, do not treat one value
   as universally established. Check whether the answer
   accurately describes the disagreement and cites the
   relevant documents.

8. Use only reference labels that appear in the supplied
   evidence context.

9. Do not invent citation references.

10. Do not treat a citation as proof unless its associated
    evidence actually supports the claim.

OUTPUT FORMAT:

Return ONLY valid JSON.

Use this exact structure:

{{
    "claims": [
        {{
            "claim": "The factual claim from the answer.",
            "citation_refs": ["S1"],
            "assessment": "supported",
            "explanation": "The cited evidence directly supports this claim."
        }}
    ]
}}

If the answer contains no meaningful factual claims,
return:

{{
    "claims": []
}}

Do not include Markdown fences or additional commentary.
"""

    response = client.interactions.create(
        model=model,
        input=prompt,
    )

    response_text = (
        response.output_text or ""
    ).strip()

    evaluation = parse_json_response(
        response_text
    )

    claims = evaluation.get("claims", [])

    if not isinstance(claims, list):
        raise ValueError(
            "Gemini returned an invalid claims structure."
        )

    return {
        "claims": claims,
        "error": None,
    }


# ============================================================
# POST-PROCESS CLAIMS
# ============================================================

def validate_claim_assessments(
    claims,
    answer,
    evidence_context,
):
    """
    Validate Gemini's claim assessments.

    Citation references must:
    1. Exist in the saved evidence context.
    2. Actually appear in the generated answer.
    """

    evidence_map = validate_evidence_context(
        evidence_context
    )

    answer_references = set(
        re.findall(
            r"\[(S\d+)\]",
            answer,
        )
    )

    validated_claims = []

    for claim_data in claims:

        if not isinstance(claim_data, dict):
            continue

        claim_text = str(
            claim_data.get("claim", "")
        ).strip()

        if not claim_text:
            continue

        citation_refs = claim_data.get(
            "citation_refs",
            [],
        )

        if not isinstance(citation_refs, list):
            citation_refs = []

        citation_refs = [
            str(reference).strip()
            for reference in citation_refs
            if isinstance(reference, str)
        ]

        citation_refs = list(
            dict.fromkeys(citation_refs)
        )

        assessment = str(
            claim_data.get(
                "assessment",
                "unsupported",
            )
        ).strip().lower()

        if assessment not in VALID_ASSESSMENTS:
            assessment = "unsupported"

        # A citation must actually appear in the answer.
        answer_citations = [
            reference
            for reference in citation_refs
            if reference in answer_references
        ]

        # A citation must also exist in saved evidence.
        valid_citations = [
            reference
            for reference in answer_citations
            if reference in evidence_map
        ]

        invalid_citations = [
            reference
            for reference in citation_refs
            if reference not in evidence_map
            or reference not in answer_references
        ]

        # A claim without a valid citation is uncited
        # or has an invalid citation.
        if not answer_citations:
            assessment = "uncited"

        elif invalid_citations:
            assessment = "unsupported"

        elif not valid_citations:
            assessment = "unsupported"

        # Keep the evaluator's assessment only when
        # its citations pass the reference checks.
        validated_claims.append(
            {
                "claim": claim_text,
                "citation_refs": citation_refs,
                "valid_citation_refs": valid_citations,
                "invalid_citation_refs": invalid_citations,
                "assessment": assessment,
                "explanation": str(
                    claim_data.get(
                        "explanation",
                        "",
                    )
                ).strip(),
            }
        )

    return validated_claims


# ============================================================
# EVALUATE ONE QUESTION
# ============================================================

def evaluate_question(
    client,
    model,
    item,
):
    """Evaluate citation grounding for one generated answer."""

    question_id = item.get(
        "id",
        "UNKNOWN",
    )

    question = item.get(
        "question",
        "",
    )

    answer = item.get(
        "answer",
        "",
    )

    evidence_context = item.get(
        "evidence_context",
        [],
    )

    print(
        f"\nEvaluating {question_id}..."
    )

    if not answer.strip():
        return {
            "id": question_id,
            "question": question,
            "claims": [],
            "total_claims": 0,
            "error": "Generated answer is empty.",
        }

    if not evidence_context:
        return {
            "id": question_id,
            "question": question,
            "claims": [],
            "total_claims": 0,
            "error": "Saved evidence_context is missing.",
        }

    evaluation = evaluate_claims_with_gemini(
        client=client,
        model=model,
        question=question,
        answer=answer,
        evidence_context=evidence_context,
    )

    if evaluation.get("error"):
        return {
            "id": question_id,
            "question": question,
            "claims": [],
            "total_claims": 0,
            "error": evaluation["error"],
        }

    validated_claims = validate_claim_assessments(
        claims=evaluation["claims"],
        answer=answer,
        evidence_context=evidence_context,
    )

    counts = {
        assessment: sum(
            1
            for claim in validated_claims
            if claim["assessment"] == assessment
        )
        for assessment in VALID_ASSESSMENTS
    }

    return {
        "id": question_id,
        "question": question,
        "claims": validated_claims,
        "total_claims": len(validated_claims),
        "supported": counts["supported"],
        "partially_supported": counts["partially_supported"],
        "unsupported": counts["unsupported"],
        "uncited": counts["uncited"],
        "error": None,
    }


# ============================================================
# CALCULATE OVERALL METRICS
# ============================================================

def calculate_metrics(results):
    """Calculate overall citation-grounding metrics."""

    successful_results = [
        result
        for result in results
        if result.get("error") is None
    ]

    failed_results = [
        result
        for result in results
        if result.get("error") is not None
    ]

    total_claims = sum(
        result.get("total_claims", 0)
        for result in successful_results
    )

    supported = sum(
        result.get("supported", 0)
        for result in successful_results
    )

    partially_supported = sum(
        result.get("partially_supported", 0)
        for result in successful_results
    )

    unsupported = sum(
        result.get("unsupported", 0)
        for result in successful_results
    )

    uncited = sum(
        result.get("uncited", 0)
        for result in successful_results
    )

    fully_supported_rate = (
        supported / total_claims * 100
        if total_claims
        else 0.0
    )

    supported_or_partial_rate = (
        (supported + partially_supported)
        / total_claims * 100
        if total_claims
        else 0.0
    )

    return {
        "total_questions": len(results),
        "successful_questions": len(successful_results),
        "failed_questions": len(failed_results),

        "total_claims": total_claims,

        "supported": supported,
        "partially_supported": partially_supported,
        "unsupported": unsupported,
        "uncited": uncited,

        "fully_supported_claim_rate": round(
            fully_supported_rate,
            2,
        ),

        "supported_or_partially_supported_rate": round(
            supported_or_partial_rate,
            2,
        ),
    }


# ============================================================
# SAVE REPORT
# ============================================================

def save_report(metrics, results):
    """Save detailed citation-grounding evaluation."""

    report = {
        "evaluation_method": (
            "Grounding against exact evidence_context "
            "used during answer generation."
        ),

        "excluded_question_ids": sorted(
            SKIPPED_QUESTION_IDS
        ),

        "metrics": metrics,

        "results": results,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("EXACT-EVIDENCE CITATION GROUNDING EVALUATION")
    print("=" * 70)

    client = None

    try:
        print("\nLoading answer-generation results...")

        evaluation_items = load_evaluation_results()

        print(
            f"Questions to evaluate: {len(evaluation_items)}"
        )

        print(
            f"Excluded questions: {len(SKIPPED_QUESTION_IDS)}"
        )

        if not evaluation_items:
            raise ValueError(
                "No questions available for evaluation."
            )

        # Check that saved evidence exists before calling Gemini.
        missing_evidence = [
            item.get("id")
            for item in evaluation_items
            if not item.get("evidence_context")
        ]

        if missing_evidence:
            raise ValueError(
                "Exact evidence is missing for these questions: "
                + ", ".join(missing_evidence)
                + ". Run evaluate_answer_generation.py again."
            )

        print("\nInitializing Gemini...")

        client, model = create_gemini_client()

        print(
            f"Gemini model: {model}"
        )

        results = []

        for item in evaluation_items:

            try:
                result = evaluate_question(
                    client=client,
                    model=model,
                    item=item,
                )

            except Exception as error:
                result = {
                    "id": item.get("id", "UNKNOWN"),
                    "question": item.get("question", ""),
                    "claims": [],
                    "total_claims": 0,
                    "error": str(error),
                }

            results.append(result)

            if result.get("error"):
                print(
                    f"Evaluation failed: {result['error']}"
                )
            else:
                print(
                    f"Claims evaluated: {result['total_claims']}"
                )

        metrics = calculate_metrics(
            results
        )

        save_report(
            metrics=metrics,
            results=results,
        )

        # ====================================================
        # FINAL REPORT
        # ====================================================

        print("\n" + "=" * 70)
        print("FINAL CITATION GROUNDING EVALUATION")
        print("=" * 70)

        print(
            f"Total questions: {metrics['total_questions']}"
        )

        print(
            f"Successful questions: {metrics['successful_questions']}"
        )

        print(
            f"Failed questions: {metrics['failed_questions']}"
        )

        print(
            f"Total factual claims: {metrics['total_claims']}"
        )

        print(
            f"Supported: {metrics['supported']}"
        )

        print(
            f"Partially supported: "
            f"{metrics['partially_supported']}"
        )

        print(
            f"Unsupported: {metrics['unsupported']}"
        )

        print(
            f"Uncited: {metrics['uncited']}"
        )

        print(
            "\nFully supported claim rate: "
            f"{metrics['fully_supported_claim_rate']:.2f}%"
        )

        print(
            "Supported or partially supported rate: "
            f"{metrics['supported_or_partially_supported_rate']:.2f}%"
        )

        print(
            "\nReport saved to:"
        )

        print(
            OUTPUT_FILE.relative_to(BASE_DIR)
        )

        print(
            "\nCitation grounding evaluation completed."
        )

    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
