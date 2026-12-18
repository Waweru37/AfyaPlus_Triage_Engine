# confidence_score.py - ask the model for a confidence score, then gate on it.
# Challenge 8: only act when the model is confident; otherwise flag for a human.
from llm_client import chat

SYSTEM_PROMPT = (
    "You are the AfyaPlus triage assistant. Given a symptom query, reply in exactly "
    "two lines:\n"
    "ANSWER: <one-sentence safe guidance>\n"
    "CONFIDENCE: <a number from 0 to 100>\n"
    "Never diagnose. Escalate emergencies."
)

CONFIDENCE_THRESHOLD = 70


def parse(reply: str):
    answer, confidence = "", 0
    for line in reply.splitlines():
        if line.upper().startswith("ANSWER:"):
            answer = line.split(":", 1)[1].strip()
        elif line.upper().startswith("CONFIDENCE:"):
            digits = "".join(c for c in line.split(":", 1)[1] if c.isdigit())
            confidence = int(digits) if digits else 0
    return answer, confidence


def main():
    query = "Patient reports persistent dry cough for two weeks with mild fever."
    reply = chat(SYSTEM_PROMPT, query, temperature=0.0, max_tokens=120)
    answer, confidence = parse(reply)
    print(f"Query: {query}")
    print(f"Answer: {answer}")
    print(f"Confidence: {confidence}")
    if confidence < CONFIDENCE_THRESHOLD:
        print(f"ACTION: confidence below {CONFIDENCE_THRESHOLD} -> route to a human reviewer (NEEDS_REVIEW).")
    else:
        print("ACTION: confidence sufficient -> return guidance to the user.")


if __name__ == "__main__":
    main()
