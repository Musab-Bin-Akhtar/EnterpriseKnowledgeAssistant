
import os
from dotenv import load_dotenv
from google import genai


def main():
    load_dotenv(override=True)

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    client = genai.Client(api_key=api_key)

    try:
        print(f"Testing Gemini API with {model}...")

        response = client.interactions.create(
            model=model,
            input="Reply with exactly: Gemini API connection successful."
        )

        print("\nGemini response:")
        print(response.output_text)

        print("\nAPI connection test passed.")

    finally:
        client.close()


if __name__ == "__main__":
    main()
