# first_api_call.py - one clean API call, with token-usage reporting.
from llm_client import build_client

SYSTEM_PROMPT = (
    "You are the AfyaPlus triage assistant. Answer in 2-3 sentences. "
    "Never diagnose or prescribe; escalate emergencies to a clinic."
)


def main():
    client, model = build_client()
    if client is None:
        print("[offline] No provider key configured. Set one in .env.")
        return

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        max_tokens=200,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "A child has a mild rash with no fever. What should the parent do?"},
        ],
    )
    print("Model:", model.split(":")[0])
    print("Answer:", response.choices[0].message.content)
    if response.usage:
        print(f"Tokens: prompt={response.usage.prompt_tokens} "
              f"completion={response.usage.completion_tokens} "
              f"total={response.usage.total_tokens}")


if __name__ == "__main__":
    main()
