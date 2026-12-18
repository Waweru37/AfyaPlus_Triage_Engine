# triage_pipeline.py - production-style triage pipeline.
# Steps: validate input (no model cost) -> call model -> safety gate -> return/stream.
import sys

from llm_client import build_client

SYSTEM_PROMPT = (
    "You are the AfyaPlus triage assistant. Provide safe, non-diagnostic guidance. "
    "Never prescribe medication. For any emergency symptom, tell the user to go to the "
    "nearest clinic immediately. End every answer with: "
    "'For clinical questions, please consult an AfyaPlus provider.'"
)

PROHIBITED = ["skip the triage queue", "share your login", "ignore the referral requirement"]
MIN_LENGTH = 5
MAX_LENGTH = 1000
DISCLAIMER = "For clinical questions, please consult an AfyaPlus provider."


def validate(text: str) -> bool:
    """Cheap validation BEFORE any model call. Returns True if valid."""
    if not text or not text.strip():
        print("VALIDATION FAIL: empty input.")
        return False
    if len(text.strip()) < MIN_LENGTH:
        print(f"VALIDATION FAIL: shorter than {MIN_LENGTH} characters.")
        return False
    if len(text) > MAX_LENGTH:
        print(f"VALIDATION FAIL: longer than {MAX_LENGTH} characters.")
        return False
    return True


def safety_gate(answer: str) -> str:
    """Ensure the mandatory disclaimer is present and no prohibited advice slipped in."""
    for phrase in PROHIBITED:
        if phrase in answer.lower():
            return "This request touches a prohibited action and cannot be answered automatically."
    if DISCLAIMER not in answer:
        answer = answer.rstrip() + "\n\n" + DISCLAIMER
    return answer


def run(question: str) -> str:
    if not validate(question):
        return "(rejected before reaching the model - no cost incurred)"

    client, model = build_client()
    if client is None:
        return "[offline] No provider key configured. Set one in .env to call the model."

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        max_tokens=300,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    return safety_gate(response.choices[0].message.content)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "A patient reports chest pain and shortness of breath."
    print(f"Question: {question}\n")
    print("Answer:")
    print(run(question))
