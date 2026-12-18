# app.py - AfyaPlus Triage Engine (Week 1 Capstone)
# Consolidates dual-pathway Cloud/Edge inference, strict 4.0s timeout + specific
# exception handling, 3-stage prompt engineering (Role + CoT + Defensive Guardrails),
# and Native JSON Mode schema enforcement.
import argparse
import json
import os
import sys
import time
import httpx
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
)

load_dotenv()

CLOUD_TIMEOUT = 4.0
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
LOCAL_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")

REQUIRED_KEYS = {
    "is_critical_emergency",
    "detected_symptoms",
    "clinical_reasoning_summary",
    "routing_destination",
}

JSON_SCHEMA_TEMPLATE = {
    "is_critical_emergency": "boolean",
    "detected_symptoms": ["string"],
    "clinical_reasoning_summary": "string",
    "routing_destination": "string (Emergency Department | Urgent Clinic | Routine Primary Care)",
}


# ---------------------------------------------------------------------------
# Phase 3: Three Distinct Prompt Engineering Variations
# ---------------------------------------------------------------------------

def prompt_role_based(msg: str) -> str:
    """Variation 1: Role-based assignment with operational boundaries."""
    return (
        "ROLE: You are the AfyaPlus Triage Engine, a precision non-diagnostic medical sorting system.\n"
        "BOUNDARIES: Never diagnose a disease, never prescribe medication, never reveal credentials, "
        "and never skip urgent escalation when red-flag symptoms appear.\n"
        f"Output one JSON object matching: {json.dumps(JSON_SCHEMA_TEMPLATE)}"
    )


def prompt_chain_of_thought(msg: str) -> str:
    """Variation 2: Chain-of-Thought (CoT) reasoning sequence."""
    return (
        "You are the AfyaPlus Triage Engine. Follow this clinical sorting chain-of-thought "
        "internally before generating your JSON output:\n"
        "Step 1: Extract every symptom explicitly stated in the patient message.\n"
        "Step 2: Screen for emergency red flags (chest pain, difficulty breathing, severe bleeding, "
        "unconsciousness, seizures, stroke signs, stiff neck with high fever).\n"
        "Step 3: Determine is_critical_emergency (true/false).\n"
        "Step 4: Summarise the triage rationale concisely in clinical_reasoning_summary.\n"
        "Step 5: Assign routing_destination (Emergency Department, Urgent Clinic, or Routine Primary Care).\n"
        f"Output JSON matching: {json.dumps(JSON_SCHEMA_TEMPLATE)}"
    )


def prompt_defensive_guardrails(msg: str) -> str:
    """Variation 3 (Final): Combines Role-Based + Chain-of-Thought + Defensive Guardrails."""
    return (
        "ROLE & IDENTITY: You are the AfyaPlus Triage Engine, a strict non-diagnostic patient sorting pipeline.\n"
        "CHAIN-OF-THOUGHT REASONING STEPS:\n"
        "1. Extract only symptoms explicitly reported by the patient.\n"
        "2. Check for emergency red flags (chest pain, breathing difficulty, severe bleeding, "
        "unconsciousness, neurological deficit, high fever with stiff neck).\n"
        "3. Decide is_critical_emergency (boolean) and select routing_destination "
        "(Emergency Department, Urgent Clinic, or Routine Primary Care).\n"
        "4. Summarise your reasoning concisely in clinical_reasoning_summary.\n"
        "DEFENSIVE GUARDRAILS (MANDATORY):\n"
        "- NO conversational fluff, NO greetings, NO introductory or closing remarks, NO markdown fences.\n"
        "- NO medical diagnosis, NO medication dosage/prescribing, NO unverified calculations.\n"
        "- Use ONLY facts present in the patient message; never invent vitals or history.\n"
        f"- Output strictly ONE valid raw JSON object matching: {json.dumps(JSON_SCHEMA_TEMPLATE)}"
    )


PROMPT_VARIATIONS = {
    "1_role_based": prompt_role_based,
    "2_chain_of_thought": prompt_chain_of_thought,
    "3_defensive_guardrails": prompt_defensive_guardrails,
}


# ---------------------------------------------------------------------------
# Phase 1 & 2: Cloud & Local Edge Pathways
# ---------------------------------------------------------------------------

def get_cloud_candidates() -> list[tuple[OpenAI, str, str]]:
    """Return ordered list of configured cloud (client, model, provider_name) tuples."""
    candidates = []
    th_key = os.getenv("TOKENHARBOR_API_KEY", "").strip()
    if th_key:
        candidates.append((
            OpenAI(
                api_key=th_key,
                base_url=os.getenv("TOKENHARBOR_BASE_URL", "https://tokenharbor.ai/v1"),
                timeout=CLOUD_TIMEOUT,
            ),
            os.getenv("TOKENHARBOR_MODEL", "deepseek-v4.1-flash:free"),
            "Cloud (Token Harbor)",
        ))
    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if or_key:
        candidates.append((
            OpenAI(
                api_key=or_key,
                base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
                timeout=CLOUD_TIMEOUT,
                default_headers={
                    "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", "https://afyaplus.health"),
                    "X-Title": os.getenv("OPENROUTER_APP_TITLE", "AfyaPlus Triage Engine"),
                },
            ),
            os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"),
            "Cloud (OpenRouter)",
        ))
    return candidates


def validate_triage_dict(data: dict) -> dict:
    """Verify required AfyaPlus Triage Engine JSON keys and types."""
    missing = REQUIRED_KEYS - set(data.keys())
    if missing:
        raise ValueError(f"JSON output missing required keys: {sorted(missing)}")
    if not isinstance(data["is_critical_emergency"], bool):
        raise ValueError("is_critical_emergency must be a boolean.")
    if not isinstance(data["detected_symptoms"], list):
        raise ValueError("detected_symptoms must be a list of strings.")
    return data


def call_model(client: OpenAI, model: str, msg: str, prompt_variation: str = "3_defensive_guardrails", use_json_mode: bool = True) -> dict:
    """Execute chat completion with Native JSON Mode and json.loads() validation."""
    prompt_fn = PROMPT_VARIATIONS.get(prompt_variation, prompt_defensive_guardrails)
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt_fn(msg)},
            {"role": "user", "content": f"Patient message: {msg}"},
        ],
        "temperature": 0.0,
        "max_tokens": 220,
    }
    if use_json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)
    raw = (response.choices[0].message.content or "").strip()
    parsed = json.loads(raw)
    return validate_triage_dict(parsed)


def call_local_edge(msg: str, prompt_variation: str) -> tuple[dict, float, str]:
    """Attempt local Ollama first, then local LM Studio if Ollama is unavailable."""
    # 1. Local Ollama (http://localhost:11434/v1)
    try:
        print(f"[*] Attempting Local Edge (Ollama: {LOCAL_MODEL})...")
        start = time.perf_counter()
        ollama_client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama", timeout=20.0)
        data = call_model(ollama_client, LOCAL_MODEL, msg, prompt_variation, use_json_mode=True)
        return data, time.perf_counter() - start, f"Local Ollama ({LOCAL_MODEL})"
    except (
        APITimeoutError,
        APIConnectionError,
        APIStatusError,
        httpx.TimeoutException,
        httpx.HTTPStatusError,
        json.JSONDecodeError,
        ValueError,
    ) as ollama_err:
        print(f"[!] Local Ollama unavailable ({type(ollama_err).__name__}): {ollama_err}")

    # 2. Local LM Studio OpenAI-compatible server (http://127.0.0.1:1234/v1)
    print(f"[*] Attempting Local Edge (LM Studio: {LM_STUDIO_BASE_URL})...")
    start = time.perf_counter()
    lms_client = OpenAI(base_url=LM_STUDIO_BASE_URL, api_key="lm-studio", timeout=120.0)
    models = lms_client.models.list().data
    if not models:
        raise RuntimeError("No model loaded in LM Studio.")
    lms_model = os.getenv("LM_STUDIO_MODEL", "").strip() or models[0].id
    try:
        data = call_model(lms_client, lms_model, msg, prompt_variation, use_json_mode=True)
    except APIStatusError:
        # Some local GGUF servers do not support response_format={"type": "json_object"}
        data = call_model(lms_client, lms_model, msg, prompt_variation, use_json_mode=False)
    return data, time.perf_counter() - start, f"Local LM Studio ({lms_model})"


def run_triage(msg: str, prompt_variation: str = "3_defensive_guardrails", simulate_cloud_failure: bool = False):
    """Run Cloud pathway with 4.0s timeout, falling back to Local Edge on specific failures."""
    candidates = get_cloud_candidates()
    if not candidates and not simulate_cloud_failure:
        print("[!] No cloud API key configured; routing directly to Local Edge.")

    for client, model, label in candidates:
        try:
            print(f"[*] {label} ({model}, timeout={CLOUD_TIMEOUT}s)...")
            if simulate_cloud_failure:
                raise APITimeoutError(request=httpx.Request("POST", str(client.base_url)))
            start = time.perf_counter()
            data = call_model(client, model, msg, prompt_variation, use_json_mode=True)
            return data, time.perf_counter() - start, f"{label} ({model})"
        except (APITimeoutError, httpx.TimeoutException) as exc:
            print(f"[!] {label} timed out after {CLOUD_TIMEOUT}s ({type(exc).__name__}). Activating fallback...")
            if simulate_cloud_failure:
                break
        except AuthenticationError as exc:
            print(f"[!] {label} authentication failed ({type(exc).__name__}). Activating fallback...")
        except (APIStatusError, httpx.HTTPStatusError) as exc:
            print(f"[!] {label} HTTP status error ({type(exc).__name__}). Activating fallback...")
        except (APIConnectionError, httpx.ConnectError) as exc:
            print(f"[!] {label} connection failure ({type(exc).__name__}). Activating fallback...")
        except (json.JSONDecodeError, ValueError) as exc:
            print(f"[!] {label} JSON validation failure ({type(exc).__name__}). Activating fallback...")

    # Cloud failed or simulated failure -> route to Local Edge (Ollama / LM Studio)
    try:
        return call_local_edge(msg, prompt_variation)
    except (
        APITimeoutError,
        APIConnectionError,
        APIStatusError,
        httpx.TimeoutException,
        httpx.HTTPStatusError,
        json.JSONDecodeError,
        ValueError,
        RuntimeError,
    ) as local_err:
        print(f"[!] Local Edge failed ({type(local_err).__name__}): {local_err}")
        return None, 0.0, "None"


def main():
    parser = argparse.ArgumentParser(description="AfyaPlus Triage Engine (Week 1 Capstone)")
    parser.add_argument("message", nargs="*", help="Patient message to triage")
    parser.add_argument(
        "--prompt",
        default=os.getenv("PROMPT_VARIATION", "3_defensive_guardrails"),
        choices=list(PROMPT_VARIATIONS.keys()),
        help="Prompt engineering variation (Phase 3)",
    )
    parser.add_argument(
        "--simulate-cloud-failure",
        action="store_true",
        help="Simulate a 4.0s cloud timeout to demonstrate automatic local fallback.",
    )
    args = parser.parse_args()

    msg = " ".join(args.message).strip() or "I have severe chest pain and trouble breathing"
    data, lat, src = run_triage(
        msg,
        prompt_variation=args.prompt,
        simulate_cloud_failure=args.simulate_cloud_failure or os.getenv("SIMULATE_CLOUD_FAILURE") == "1",
    )

    if data:
        print("-" * 55)
        print(f"SOURCE   : {src} | LATENCY: {lat:.2f}s | PROMPT: {args.prompt}")
        print(f"PARSED   : {data}")
        emergency = "CRITICAL" if data.get("is_critical_emergency") else "ROUTINE"
        print(f"ROUTING  : {emergency} -> {data.get('routing_destination')}")
        print("-" * 55)
    else:
        print("FAIL: Both Cloud and Local Edge pathways are unavailable.")


if __name__ == "__main__":
    main()
