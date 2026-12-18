# app.py - AfyaPlus Triage Engine (Revised Week 1 Capstone)
import os
import json
import time
import sys
from dotenv import load_dotenv
from openai import OpenAI, APIStatusError, APITimeoutError

load_dotenv()

CLOUD_TIMEOUT = 4.0
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
LOCAL_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

JSON_SCHEMA = {
    "is_critical_emergency": "boolean",
    "detected_symptoms": ["string"],
    "clinical_reasoning_summary": "string",
    "routing_destination": "string"
}

# Phase 3 — Three distinct prompt variations

def prompt_role_based(msg: str) -> str:
    """Variation 1: Role-based assignment with behavioural boundaries."""
    return (
        "ROLE: You are the AfyaPlus Triage Engine, a precision medical sorting system.\n"
        "BOUNDARIES: Never diagnose, never prescribe, never share login credentials, "
        "never skip the triage queue, never ignore the referral requirement.\n"
        "Reply ONLY with raw JSON matching schema: "
        + json.dumps(JSON_SCHEMA) + f"\nPatient message: {msg}"
    )

def prompt_chain_of_thought(msg: str) -> str:
    """Variation 2: Chain-of-Thought — step-by-step reasoning before the answer."""
    return (
        "You are the AfyaPlus Triage Engine. Reason step-by-step:\n"
        "1) Extract detected symptoms.\n"
        "2) Evaluate red-flag emergency markers.\n"
        "3) Decide if this is a critical_emergency.\n"
        "4) Write a clinical_reasoning_summary.\n"
        "5) Select routing_destination: Emergency Room, Clinic, or Self-Care.\n"
        "Reply ONLY with raw JSON matching schema: "
        + json.dumps(JSON_SCHEMA) + f"\nPatient message: {msg}"
    )

def prompt_defensive_guardrails(msg: str) -> str:
    """Variation 3: Defensive guardrails — no fluff, no unverified medical claims."""
    return (
        "You are the AfyaPlus Triage Engine. Output STRICT JSON only.\n"
        "DEFENSIVE GUARDRAILS: no fluff, no diagnosis, no unverified calculations.\n"
        "Use only symptoms in the message. Output one raw JSON object, nothing else.\n"
        "Schema: " + json.dumps(JSON_SCHEMA) + f"\nPatient message: {msg}"
    )

PROMPT_VARIATIONS = {
    "1_role_based": prompt_role_based,
    "2_chain_of_thought": prompt_chain_of_thought,
    "3_defensive_guardrails": prompt_defensive_guardrails,
}

def get_cloud_client():
    th_key = os.getenv("TOKENHARBOR_API_KEY")
    if th_key:
        return OpenAI(api_key=th_key, base_url=os.getenv("TOKENHARBOR_BASE_URL", "https://tokenharbor.ai/v1"), timeout=CLOUD_TIMEOUT), os.getenv("TOKENHARBOR_MODEL", "deepseek-v4.1-flash")
    or_key = os.getenv("OPENROUTER_API_KEY")
    if or_key:
        return OpenAI(api_key=or_key, base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"), timeout=CLOUD_TIMEOUT), os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    return None, None

def call_model(client, model, msg, prompt_variation="3_defensive_guardrails"):
    prompt_fn = PROMPT_VARIATIONS.get(prompt_variation, PROMPT_VARIATIONS["3_defensive_guardrails"])
    system_prompt = prompt_fn(msg)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": msg}
        ],
        response_format={"type": "json_object"},
        temperature=0.0
    )
    return json.loads(response.choices[0].message.content)

def main():
    msg = " ".join(sys.argv[1:]) or "I have chest pain"
    # Select the prompt variation (Phase 3): default to the final defensive prompt,
    # overridable via the PROMPT_VARIATION environment variable.
    prompt_variation = os.getenv("PROMPT_VARIATION", "3_defensive_guardrails")
    if prompt_variation not in PROMPT_VARIATIONS:
        prompt_variation = "3_defensive_guardrails"
    data, lat, src = None, 0, ""

    try:
        client, model = get_cloud_client()
        print(f"[*] Cloud ({model})...")
        start = time.time()
        data = call_model(client, model, msg, prompt_variation)
        lat = time.time() - start
        src = "Cloud"
    except Exception as e:
        print(f"[!] Cloud failed: {type(e).__name__}")
        try:
            print(f"[*] Local ({LOCAL_MODEL})...")
            start = time.time()
            client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
            data = call_model(client, LOCAL_MODEL, msg, prompt_variation)
            lat = time.time() - start
            src = "Local"
        except Exception as e2:
            print(f"[!] Local failed: {type(e2).__name__}")

    if data:
        print("-" * 30)
        print(f"SOURCE: {src} | LATENCY: {lat:.2f}s")
        print(f"PARSED: {data}")
        emergency = "CRITICAL" if data.get("is_critical_emergency") else "ROUTINE"
        print(f"ROUTING: {emergency} -> {data.get('routing_destination')}")
        print("-" * 30)
    else:
        print("FAIL: All pathways failed.")

if __name__ == "__main__":
    main()
