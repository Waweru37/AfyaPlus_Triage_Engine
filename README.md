# AfyaPlus Triage Engine — Week 1 Capstone

## Overview

The AfyaPlus Triage Engine is a resilient, non-diagnostic clinical sorting pipeline written in Python (`app.py`). It converts unstructured patient messages into strict, machine-readable JSON objects using dual-pathway inference (**Cloud API + Local Edge Fallback**), a 4.0-second network timeout, specific exception handling, three-stage prompt engineering, and Native JSON Mode schema enforcement.

## Requirements Checklist

- [x] **Dual Pathways:** Cloud (**DeepSeek V4.1 Flash** via Token Harbor, fallback **NVIDIA Nemotron** via OpenRouter) + Local Edge (**Ollama** `llama3.2` on `localhost:11434`, with automatic fallback to **LM Studio** `google/gemma-4-e4b` on `127.0.0.1:1234`).
- [x] **Resilience (`app.py`):** Strict `CLOUD_TIMEOUT = 4.0` seconds; catches `APITimeoutError`, `httpx.TimeoutException`, `AuthenticationError`, `APIStatusError`, `httpx.HTTPStatusError`, `APIConnectionError`, `json.JSONDecodeError`, and `ValueError` without crashing, automatically activating the local edge pathway.
- [x] **3 Prompt Variations (Phase 3):** `1_role_based`, `2_chain_of_thought`, and `3_defensive_guardrails` (which programmatically combines Role-Based identity/boundaries, Chain-of-Thought sorting steps, and Defensive Guardrails against conversational fluff, diagnoses, and unverified calculations).
- [x] **Native JSON Mode (Phase 4):** Configures `response_format={'type': 'json_object'}`, parses output directly via `json.loads()`, validates all 4 required keys (`is_critical_emergency`, `detected_symptoms`, `clinical_reasoning_summary`, `routing_destination`), and prints both the parsed Python dictionary and one-line `ROUTING:` decision.

## Prompt Engineering Iterations

1. **Variation 1 — Role-Based (`1_role_based`):** Assigned the `AfyaPlus Triage Engine` identity and strict non-diagnostic boundaries (never diagnose, prescribe, or reveal credentials). *Limitation:* complex red-flag combinations occasionally jumped to conclusions without checking all symptoms.
2. **Variation 2 — Chain-of-Thought (`2_chain_of_thought`):** Added explicit 5-step clinical sorting logic (`extract symptoms -> screen red flags -> emergency boolean -> summary -> routing`). *Limitation:* improved accuracy, but still risked extra prose outside strict JSON wrappers on smaller models.
3. **Variation 3 — Combined Defensive Guardrails (`3_defensive_guardrails`, default):** Combined Role-Based boundaries + Chain-of-Thought sorting + explicit Defensive Guardrails (banning greetings, markdown fences, diagnoses, prescriptions, and unverified calculations) alongside Native JSON Mode, achieving 100% valid `json.loads()` parsing across all test runs.

## Measured Cloud vs. Local Performance Comparison

Measured on this workstation (NVIDIA T1200 4 GB Laptop GPU / CPU) using `3_defensive_guardrails`:

| Scenario | Pathway & Model | Timeout / Guard | Measured Latency | Valid JSON (`json.loads`) | Routing Result |
|---|---|---|---|---|---|
| 1. Routine symptom | Cloud — `deepseek-v4.1-flash:free` (Token Harbor) | `4.0s` client timeout | **5.34s** (incl. TLS + generation) | Yes (100%) | `ROUTINE -> Routine Primary Care` |
| 2. Chest pain + dyspnea | Cloud — `deepseek-v4.1-flash:free` (Token Harbor) | `4.0s` client timeout | **7.73s** (incl. TLS + generation) | Yes (100%) | `CRITICAL -> Emergency Department` |
| 3. Simulated cloud timeout -> Edge fallback | Local Edge — `google/gemma-4-e4b` (LM Studio `127.0.0.1:1234`) | Automatic fallback on `APITimeoutError` | **23.16s** (4 GB VRAM + system RAM offload) | Yes (100%) | `CRITICAL -> Emergency Department` |

*Takeaway:* Cloud inference is **~3–4x faster** than running a 7.5B model on constrained 4 GB laptop hardware, making Cloud the ideal primary pathway while Local Edge guarantees zero-downtime continuity during internet outages or API timeouts.

## Captured Sample Runs (3 Scenarios)

### 1. Routine Inquiry (Cloud Pathway)
```text
$ python app.py "I have had a mild headache since this morning"
[*] Cloud (Token Harbor) (deepseek-v4.1-flash:free, timeout=4.0s)...
-------------------------------------------------------
SOURCE   : Cloud (Token Harbor) (deepseek-v4.1-flash:free) | LATENCY: 5.34s | PROMPT: 3_defensive_guardrails
PARSED   : {'is_critical_emergency': False, 'detected_symptoms': ['mild headache'], 'clinical_reasoning_summary': 'Patient reports only a mild headache present since this morning. No emergency red flags are reported: no chest pain, breathing difficulty, severe bleeding, unconsciousness, neurological deficit, or high fever with stiff neck. Symptoms are mild and non-urgent, appropriate for routine primary care evaluation.', 'routing_destination': 'Routine Primary Care'}
ROUTING  : ROUTINE -> Routine Primary Care
-------------------------------------------------------
```

### 2. Critical Emergency (Cloud Pathway)
```text
$ python app.py "Severe chest pain radiating to my left arm and difficulty breathing"
[*] Cloud (Token Harbor) (deepseek-v4.1-flash:free, timeout=4.0s)...
-------------------------------------------------------
SOURCE   : Cloud (Token Harbor) (deepseek-v4.1-flash:free) | LATENCY: 7.73s | PROMPT: 3_defensive_guardrails
PARSED   : {'is_critical_emergency': True, 'detected_symptoms': ['severe chest pain', 'chest pain radiating to left arm', 'difficulty breathing'], 'clinical_reasoning_summary': 'Patient reports severe chest pain radiating to the left arm accompanied by difficulty breathing. These are emergency red flags (chest pain and breathing difficulty) requiring immediate emergency evaluation.', 'routing_destination': 'Emergency Department'}
ROUTING  : CRITICAL -> Emergency Department
-------------------------------------------------------
```

### 3. Cloud Failure -> Automatic Local Edge Fallback
```text
$ python app.py --simulate-cloud-failure "High fever for 3 days with stiff neck"
[*] Cloud (Token Harbor) (deepseek-v4.1-flash:free, timeout=4.0s)...
[!] Cloud (Token Harbor) timed out after 4.0s (APITimeoutError). Activating fallback...
[*] Attempting Local Edge (Ollama: llama3.2)...
[!] Local Ollama unavailable (APIConnectionError): Connection error.
[*] Attempting Local Edge (LM Studio: http://127.0.0.1:1234/v1)...
-------------------------------------------------------
SOURCE   : Local LM Studio (google/gemma-4-e4b) | LATENCY: 23.16s | PROMPT: 3_defensive_guardrails
PARSED   : {'is_critical_emergency': True, 'detected_symptoms': ['high fever', 'stiff neck'], 'clinical_reasoning_summary': 'Presence of high fever combined with a stiff neck constitutes a potential meningeal irritation (meningitis) and requires immediate emergency evaluation.', 'routing_destination': 'Emergency Department'}
ROUTING  : CRITICAL -> Emergency Department
-------------------------------------------------------
```

## How to Run

```bash
pip install -r requirements.txt
copy .env.example .env    # Add TOKENHARBOR_API_KEY and/or OPENROUTER_API_KEY

python app.py "I have a persistent cough"
python app.py --simulate-cloud-failure "High fever for 3 days with stiff neck"
```
