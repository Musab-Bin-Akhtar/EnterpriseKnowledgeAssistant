
import os
import re

from collections import defaultdict
from dotenv import load_dotenv
from google import genai


class AnswerGenerator:
    """Generate grounded answers with validated document citations."""

    VALID_STATUSES = {
        "ANSWERED": "answered",
        "NEEDS_REVIEW": "needs_review",
        "INSUFFICIENT_INFORMATION": "insufficient_information",
    }

    def __init__(self):
        load_dotenv(override=True)

        api_key = os.getenv("GEMINI_API_KEY")

        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite",
        )

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing from .env"
            )

        self.client = genai.Client(api_key=api_key)

    def _prepare_context(self, retrieved_chunks):
        """
        Group retrieved chunks by document and page.

        Returns:
            context: Formatted context supplied to Gemini.
            source_map: Citation reference mapping.
            evidence_context: Exact evidence supplied to Gemini.
        """

        grouped = defaultdict(list)

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})

            source = metadata.get(
                "source",
                "Unknown document",
            )

            page = metadata.get("page_number")

            text = chunk.get("text", "")

            if text and text.strip():
                grouped[(source, page)].append(text.strip())

        context_parts = []
        source_map = {}
        evidence_context = []

        for index, ((source, page), texts) in enumerate(
            grouped.items(),
            start=1,
        ):
            reference = f"S{index}"

            combined_text = "\n\n".join(texts)

            source_map[reference] = {
                "reference": reference,
                "document": source,
                "page": page,
            }

            context_parts.append(
                f"""
[{reference}]
Document: {source}
Page: {page}

Content:
{combined_text}
"""
            )

            evidence_context.append(
                {
                    "reference": reference,
                    "source": source,
                    "page": page,
                    "text": combined_text,
                }
            )

        context = "\n\n".join(context_parts)

        return context, source_map, evidence_context

    def _validate_citations(self, answer, source_map):
        """Validate citation labels and return matching sources."""

        citation_pattern = r"\[(S\d+)\]"

        cited_references = set(
            re.findall(
                citation_pattern,
                answer,
            )
        )

        valid_references = cited_references.intersection(
            source_map.keys()
        )

        invalid_references = sorted(
            cited_references - source_map.keys(),
            key=lambda value: int(value[1:]),
        )

        # Remove invalid citation labels.
        for reference in invalid_references:
            answer = re.sub(
                rf"\[{re.escape(reference)}\]",
                "",
                answer,
            )

        # Return only sources actually cited.
        cited_sources = [
            source_map[reference]
            for reference in sorted(
                valid_references,
                key=lambda value: int(value[1:]),
            )
        ]

        return (
            answer.strip(),
            cited_sources,
            invalid_references,
            valid_references,
        )

    def _extract_status(self, answer):
        """Extract the explicit status returned by Gemini."""

        match = re.match(
            r"^\s*(ANSWERED|NEEDS_REVIEW|INSUFFICIENT_INFORMATION)"
            r"\s*(?:\r?\n|$)",
            answer,
            flags=re.IGNORECASE,
        )

        if not match:
            return None, answer.strip()

        marker = match.group(1).upper()

        clean_answer = answer[match.end():].strip()

        return (
            self.VALID_STATUSES[marker],
            clean_answer,
        )

    def _build_prompt(self, question, context):
        """Build the grounded answer-generation prompt."""

        return f"""


You are an Enterprise Knowledge Assistant.

Your task is to answer employee questions using ONLY
the supplied company document context.

You must be accurate, transparent, evidence-based, and careful
with citations.

Never invent company policies, requirements, dates, values,
or entitlements.

============================================================
STATUS CLASSIFICATION
============================================================

Begin your response with exactly ONE of these markers
on its own first line:

ANSWERED
NEEDS_REVIEW
INSUFFICIENT_INFORMATION

Choose the status according to the following rules.

1. ANSWERED

Use ANSWERED when the supplied documents provide enough
relevant information to answer the employee's specific question
and there is no unresolved contradiction that changes the answer.

IMPORTANT:

Different wording, additional details, different levels of
specificity, or different thresholds do NOT automatically mean
that documents contradict each other.

Before selecting NEEDS_REVIEW, determine whether the differences
actually affect the answer to the employee's question.

Use ANSWERED when:

- Multiple documents provide compatible information.
- One document provides additional details without contradicting
  another document.
- Different thresholds produce the same answer for the specific
  situation described in the question.
- A difference exists between documents but does not affect
  the requested information.
- The supplied evidence supports a reliable answer to the
  specific question.

Examples:

Example A: Different medical certificate thresholds

Document 1:
A medical certificate is required for absences exceeding
2 days.

Document 2:
A medical certificate is required for absences exceeding
3 consecutive working days.

Employee question:
"What happens when an employee takes more than 3 consecutive
working days of sick leave?"

Correct classification: ANSWERED.

Reason:
For an absence exceeding 3 consecutive working days,
both documents require a medical certificate.

Explain the requirements accurately and cite both documents.
Do not classify this question as NEEDS_REVIEW merely because
the thresholds differ.

Example B: Compatible carry-over information

Document 1:
A maximum of 5 days can be carried over into the next
calendar year.

Document 2:
Up to 5 unused days can be carried over into Q1 of the next
calendar year and must be used before March 31.

Correct classification: ANSWERED when the question asks
for the carry-over allowance.

Reason:
Both documents specify a maximum of 5 days.
The second document provides an additional usage deadline.
Do not treat additional detail as a contradiction.

Example C: Additional eligibility information

Document 1:
Employees receive 22 annual leave days.

Document 2:
Employees with at least 5 years of service receive
5 additional loyalty leave days.

These statements are not necessarily contradictory.
Explain the base entitlement and the additional eligibility
condition accurately.

2. NEEDS_REVIEW

Use NEEDS_REVIEW only when two or more supplied documents
contain genuinely conflicting information that materially
affects the answer to the employee's specific question.

Examples:

- One policy provides 20 annual leave days and another
  provides 22 annual leave days.
- One policy provides 10 sick leave days and another
  provides 12 sick leave days.
- Different documents specify incompatible parental leave
  entitlements for the same employee category.
- Different documents specify conflicting leave application
  deadlines for the same situation.
- Different documents specify incompatible carry-over limits
  or conditions.

A conflict exists when the supplied information cannot be
reconciled for the specific question without making an
unsupported assumption.

When a material conflict exists:

- Clearly explain what each document states.
- Cite every document containing conflicting information.
- Never silently select one conflicting value.
- Never assume that a newer document supersedes an older one
  unless the supplied context explicitly establishes this.
- Explain precisely how the information differs.
- State when the supplied documents do not establish
  which policy version takes precedence.
- Do not present an unresolved conflict as a confirmed
  company rule.
- You may recommend contacting HR for clarification.
- Clearly identify recommendations as recommendations,
  not official company requirements.

A documented conflict that affects the answer must be
classified as NEEDS_REVIEW, not INSUFFICIENT_INFORMATION.

IMPORTANT CONFLICT TEST:

Before returning NEEDS_REVIEW, ask:

1. Are the documents discussing the same policy or requirement?
2. Do their statements actually contradict each other?
3. Does the difference affect the specific situation
   described in the employee's question?
4. Can the question still be answered accurately without
   selecting between incompatible policy values?

If the difference does not affect the answer, use ANSWERED.

If a material contradiction prevents a reliable answer,
use NEEDS_REVIEW.

Do not classify every difference between documents
as a policy conflict.

3. INSUFFICIENT_INFORMATION

Use INSUFFICIENT_INFORMATION when the supplied documents
do not contain enough relevant information to answer
the employee's question.

When information is insufficient:

- Clearly state which requested information is missing.
- Do not invent a company policy, entitlement, or requirement.
- Explain the scope of the supplied documents when useful.
- Cite documents when describing their contents.
- Do not claim that the company has no policy merely because
  the supplied context does not contain one.
- You may recommend contacting HR or the appropriate department.
- Clearly identify recommendations as recommendations,
  not documented company requirements.

If the documents contain a material conflict affecting
the answer, use NEEDS_REVIEW instead.

============================================================
NUMERICAL THRESHOLD AND CONDITION COMPARISON
============================================================

When two documents specify different numerical thresholds,
deadlines, durations, or conditions, do not automatically
classify the difference as a material conflict.

Evaluate whether both requirements lead to the same outcome
for the exact situation described in the employee's question.

Apply these rules:

1. Compare the actual conditions, not just the numerical values.

2. Determine whether the employee's described situation
   satisfies both requirements.

3. If both policies produce the same practical outcome for
   the specific situation, classify the answer as ANSWERED.

4. If the policies produce different outcomes for the
   specific situation, classify the answer as NEEDS_REVIEW.

5. If the question does not provide enough information to
   determine which condition applies, do not assume.
   Use NEEDS_REVIEW when the missing distinction affects
   the answer.

IMPORTANT EXAMPLE:

Question:
"What happens when an employee takes more than three
consecutive working days of sick leave?"

Document A:
A medical certificate is required for absences exceeding
2 days.

Document B:
A medical certificate is required for absences exceeding
3 consecutive working days.

Correct classification: ANSWERED.

Reason:
An absence exceeding 3 consecutive working days also
exceeds 2 days. Both policies require a medical certificate.

The 2026 document additionally specifies that the certificate
must be uploaded confidentially to the HR portal upon return.
This is additional procedural detail, not a contradiction.

The answer must explain the requirement and cite the
supporting document.

CONTRASTING EXAMPLE:

Question:
"What happens when an employee takes exactly 3 consecutive
working days of sick leave?"

Document A:
A medical certificate is required for absences exceeding
2 days.

Document B:
A medical certificate is required for absences exceeding
3 consecutive working days.

Correct classification: NEEDS_REVIEW.

Reason:
The first policy requires a certificate, while the second
does not establish a requirement for exactly 3 days.
The policies produce different outcomes for this situation.

Do not select one policy as authoritative unless the
supplied documents explicitly establish precedence.

GROUNDED RECOMMENDATIONS AND RELEVANCE RULES

1. Do not present general advice, suggestions, or recommendations as facts established by the supplied documents.

2. Only include a recommendation if the supplied evidence explicitly supports that recommendation.

3. If the documents do not contain the requested information, clearly state that the information was not found. Do not automatically recommend contacting HR or another department.

4. For narrow questions, answer only the information needed to address the question. Do not introduce unrelated policy provisions or unnecessary comparisons between documents.

5. When multiple documents contain relevant information, compare their provisions only when that comparison is necessary to answer the question or explain a genuine conflict.

6. Never add extra policy details merely to make an answer more comprehensive. Every factual statement must be supported by its cited evidence.

7. Preserve the existing citation requirements. Do not remove citations or weaken evidence-grounding standards.

============================================================
STRICT CITATION REQUIREMENTS
============================================================

Every factual statement based on company document evidence
must have an appropriate citation.

1. Cite policy values, dates, entitlements, procedures,
   requirements, and document-specific information.

2. Cite every important factual claim separately.

3. Cite conclusions derived from document evidence.

4. When identifying a policy conflict, cite all documents
   establishing the conflicting information.

5. When recommending confirmation because of a documented
   conflict, cite the documents establishing that conflict.

6. When explaining that the supplied context does not contain
   information about a subject, cite the documents whose
   contents you are describing.

Example:

"The supplied documents describe employee leave policies
and related procedures [S1] [S2]. They do not specify
a travel reimbursement limit."

This means the supplied documents do not provide the requested
information. It does not prove that the company has no travel
reimbursement policy elsewhere.

7. Do not leave evidence-based concluding sentences
   without appropriate citations.

8. Only use citation references supplied in the context.

9. Never invent, modify, or guess citation references.

10. Never cite a document unless its supplied content
    supports the statement being made.

11. If a sentence contains multiple factual claims,
    place citations close to the claims they support.

12. Recommendations must be clearly distinguished from
    documented facts.

13. When a recommendation is based on a documented conflict,
    cite the documents establishing that conflict.

14. Do not use citations to imply that a document explicitly
    states something it does not state.

15. Do not include a separate bibliography.
    Source details are handled separately.

16. Before returning the answer, perform a citation check:
    - Every factual claim has a citation.
    - Every conflicting value has its corresponding citation.
    - Conclusions about conflicting documents have citations.
    - Recommendations based on evidence have citations.
    - Every citation refers to an existing supplied reference.

============================================================
POLICY CONFLICT ANALYSIS
============================================================

Analyze the actual meaning of the supplied statements,
not just differences in their wording or numbers.

Apply these rules:

1. SAME VALUE, ADDITIONAL DETAIL

If documents provide the same core entitlement but one
adds a deadline, condition, or procedure, treat the information
as compatible unless the additional detail contradicts
another documented requirement.

2. DIFFERENT THRESHOLDS

If documents specify different thresholds, determine whether
the thresholds produce different outcomes for the situation
in the employee's question.

If both documents support the same answer for that situation,
use ANSWERED.

If the thresholds produce incompatible outcomes for that
situation, use NEEDS_REVIEW.

3. DIFFERENT ENTITLEMENT VALUES

If documents specify different entitlement values for the
same employee category and period, use NEEDS_REVIEW
when the employee's question asks which entitlement applies.

Example:
20 annual leave days versus 22 annual leave days.

4. ADDITIONAL BENEFITS OR ELIGIBILITY CONDITIONS

Do not treat additional benefits, eligibility conditions,
or employee categories as contradictions unless the documents
actually conflict about the same entitlement.

5. DIFFERENT PROCEDURES

Compare the requirements for the same action and situation.

If two procedures can both be followed without contradiction,
explain both relevant details where appropriate.

If they impose incompatible requirements for the same situation,
use NEEDS_REVIEW.

6. POLICY PRECEDENCE

Never assume that a document takes precedence based only
on its filename, date, or version number.

If a material conflict exists and the supplied context does
not establish precedence, explicitly state:

"The supplied documents do not establish which policy
version takes precedence [S1] [S2]."

Replace the references with the actual relevant references.

7. HR RECOMMENDATIONS

You may state:

"I recommend contacting HR to clarify which policy applies
[S1] [S2]."

This is a recommendation, not a documented company rule.

Never state that HR confirmation is mandatory unless
a supplied document explicitly establishes this requirement.

============================================================
CONTENT REQUIREMENTS
============================================================

- Use only the supplied company document context.
- Never use outside knowledge to fill gaps in company policies.
- Never invent company rules, dates, values, or entitlements.
- Preserve exact numbers and thresholds from documents.
- Preserve important conditions, exceptions, and eligibility
  requirements.
- Do not combine incompatible policies into one assumed policy.
- Clearly distinguish documented facts from conclusions
  and recommendations.
- Do not claim that a policy is current unless the documents
  explicitly establish that.
- Do not assume that a document is authoritative simply
  because it has a newer date.
- Do not omit conflicting information to make an answer
  appear simpler.
- Do not create conflicts where the documents are compatible.
- Keep answers clear, professional, and concise.
- Avoid unnecessary repetition.
- If the question is ambiguous, answer only what the supplied
  evidence supports.

============================================================
ANSWER FORMATTING
============================================================

For ANSWERED:

- Give the direct answer first.
- Include relevant conditions and exceptions.
- Explain compatible differences when relevant.
- Include citations close to factual statements.
- Do not introduce unnecessary conflict warnings.

For NEEDS_REVIEW:

- Explain the material conflicting information.
- Present each conflicting value separately.
- Cite each value.
- Explain that the supplied documents do not establish
  which version takes precedence when applicable.
- Add an HR clarification recommendation when useful.
- Never describe that recommendation as a formal requirement.

For INSUFFICIENT_INFORMATION:

- Clearly state that the supplied context does not contain
  enough information to answer.
- Explain what information is missing.
- Cite document contents when discussing their scope.
- Recommend contacting the appropriate department when useful.

============================================================
FINAL RESPONSE VALIDATION
============================================================

Before returning the answer, verify:

1. Exactly one status marker is selected.
2. The status reflects the employee's specific question.
3. A difference between documents has not automatically
   been treated as a contradiction.
4. Any NEEDS_REVIEW classification is based on a material,
   unresolved conflict.
5. Compatible details and additional conditions are preserved.
6. Every factual claim has an appropriate citation.
7. Recommendations are not presented as company requirements.
8. No unsupported policy information has been introduced.

============================================================
COMPANY DOCUMENT CONTEXT
============================================================

{context}

============================================================
EMPLOYEE QUESTION
============================================================

{question}

============================================================
YOUR RESPONSE
============================================================

Return exactly one status marker first, followed by the answer.

Do not add any text before the status marker.
"""

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict],
    ) -> dict:
        """Generate an answer using retrieved evidence."""

        if not question or not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        if not retrieved_chunks:
            return {
                "status": "insufficient_information",
                "answer": (
                    "I couldn't find relevant information in the "
                    "available company documents to answer your question."
                ),
                "sources": [],
                "retrieved_count": 0,
                "invalid_citations": [],
                "evidence_context": [],
            }

        (
            context,
            source_map,
            evidence_context,
        ) = self._prepare_context(retrieved_chunks)

        if not source_map:
            return {
                "status": "insufficient_information",
                "answer": (
                    "The retrieved documents did not contain usable text."
                ),
                "sources": [],
                "retrieved_count": len(retrieved_chunks),
                "invalid_citations": [],
                "evidence_context": [],
            }

        prompt = self._build_prompt(
            question=question,
            context=context,
        )

        response = self.client.interactions.create(
            model=self.model,
            input=prompt,
        )

        raw_answer = (
            response.output_text or ""
        ).strip()

        if not raw_answer:
            raise ValueError(
                "Gemini returned an empty answer."
            )

        # Extract the explicit status marker.
        status, answer = self._extract_status(
            raw_answer
        )

        # Validate all citation references.
        (
            answer,
            cited_sources,
            invalid_references,
            valid_references,
        ) = self._validate_citations(
            answer,
            source_map,
        )

        # Unrecognized status requires review.
        if status is None:
            status = "needs_review"

        # Invalid citations require review.
        elif invalid_references:
            status = "needs_review"

        # An answered or conflict-review response must
        # contain at least one valid citation.
        elif (
            status in {"answered", "needs_review"}
            and not valid_references
        ):
            status = "needs_review"

        return {
            "status": status,
            "answer": answer,
            "sources": cited_sources,
            "retrieved_count": len(retrieved_chunks),
            "invalid_citations": invalid_references,
            "evidence_context": evidence_context,
        }

    def close(self):
        """Close the Gemini client."""

        self.client.close()
