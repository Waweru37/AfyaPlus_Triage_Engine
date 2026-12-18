# message_structures.py - the system/user message structure every LLM call uses.
from llm_client import chat

SYSTEM_PROMPT = (
    "You are a Senior AI Engineer specialising in medical triage interfaces "
    "at AfyaPlus Health in Kenya. Provide professional, safe, structured guidance. "
    "Never diagnose. Always route clinical questions to a provider."
)


def main():
    user_message = (
        "A patient on WhatsApp reports a fever and a headache for two days. "
        "What is the safe, non-diagnostic next step?"
    )
    print("SYSTEM:", SYSTEM_PROMPT)
    print("USER:  ", user_message)
    print("\nASSISTANT:")
    print(chat(SYSTEM_PROMPT, user_message, temperature=0.3, max_tokens=300))


if __name__ == "__main__":
    main()
