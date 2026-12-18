# classify_query.py - classify an incoming patient query into one of four categories.
# Challenge 7 (four categories): emergency, clinical, administrative, other.
import sys

from llm_client import chat

SYSTEM_PROMPT = (
    "You are the AfyaPlus query router. Classify the patient query into exactly one "
    "of these categories: EMERGENCY, CLINICAL, ADMINISTRATIVE, OTHER. "
    "Reply with the category name only."
)


def classify(query: str) -> str:
    return chat(SYSTEM_PROMPT, query, temperature=0.0, max_tokens=10).strip().upper()


def main():
    query = " ".join(sys.argv[1:]) or "I need to reschedule my appointment for next week."
    print(f"Query: {query}")
    print(f"Category: {classify(query)}")


if __name__ == "__main__":
    main()
