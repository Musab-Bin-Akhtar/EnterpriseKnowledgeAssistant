
import os
import re

from dotenv import load_dotenv
from google import genai


class QueryRewriter:
    """Rewrite employee questions for better document retrieval."""

    def __init__(self):
        load_dotenv(override=True)

        api_key = os.getenv("GEMINI_API_KEY")
        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing from .env")

        self.client = genai.Client(api_key=api_key)

    def rewrite_query(self, question: str) -> str:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = question.strip()

        prompt = f"""
You are a query rewriting assistant for an Enterprise Knowledge Assistant.

Your task is to rewrite employee questions into clear search queries
for retrieving relevant company documents.

Rules:
1. Preserve the original meaning and intent.
2. Do not answer the employee's question.
3. Do not invent company policies, facts, or details.
4. Preserve important names, dates, departments, and policy terms.
5. Expand vague wording only when the intended meaning is clear.
6. Return only the rewritten search query.
7. Do not include explanations or quotation marks.

Employee question:
{question}
"""

        try:
            response = self.client.interactions.create(
                model=self.model,
                input=prompt,
            )

            rewritten_query = (response.output_text or "").strip()

            if not rewritten_query:
                raise ValueError("Gemini returned an empty response.")

            rewritten_query = re.sub(
                r'^["\'](.*)["\']$',
                r'\1',
                rewritten_query,
            ).strip()

            return rewritten_query or question

        except Exception as error:
            print(f"Query rewriting failed: {error}")
            print("Using the original question instead.")
            return question

    def close(self):
        self.client.close()
