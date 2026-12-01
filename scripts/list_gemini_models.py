
import os
from dotenv import load_dotenv
from google import genai

def main():
    load_dotenv(override=True)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    client = genai.Client(api_key=api_key)

    try:
        print("\nModels available to your API key:\n")

        for model in client.models.list():
            actions = getattr(model, "supported_actions", []) or []

            if "generateContent" in actions:
                print(model.name)

    finally:
        client.close()

if __name__ == "__main__":
    main()
