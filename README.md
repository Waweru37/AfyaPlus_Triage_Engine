# AfyaPlus Triage Engine — Revised Week 1 Capstone

## Overview
The AfyaPlus Triage Engine is a production-grade inference system designed to process patient messages, extract clinical data, and route them based on urgency. It implements a resilient dual-pathway architecture (Cloud + Local Fallback) with strict performance and safety constraints.

## Requirements Checklist
- [x] **app.py**: Consolidated production script.
- [x] **Dual Pathways**: Cloud (OpenRouter/Token Harbor) + Local (Ollama llama3.2).
- [x] **Resilience**: 4.0s network timeout + automatic local fallback on failure.
- [x] **Native JSON Mode**: `response_format={'type': 'json_object'}` enforced.
- [x] **Structured Prompting**: Combined Role-based, Chain-of-Thought, and Defensive Guardrails.
- [x] **Output**: Parsed Python dictionary + one-line routing decision.

## Architecture & Infrastructure
| Feature | Cloud Pathway | Edge (Local) Pathway |
|---------|---------------|----------------------|
| **Model** | GPT-4o-mini / DeepSeek V4.1 | llama3.2 / mistral |
| **Connectivity** | Token Harbor / OpenRouter | Ollama (localhost:11434) |
| **Latency (Avg)** | ~1.5s - 4.5s | ~0.8s - 3.0s (Hardware dependent) |
| **Resilience** | 4s Timeout | Primary Fallback Target |

## Prompt Engineering Iterations
### 1. Role-Based
*Iteration*: Initial prompt just asked to "be a triage nurse".
*Refinement*: Defined "AfyaPlus Triage Engine" as a precision sorting system with strict boundaries (no diagnosis, no prescribing).

### 2. Chain-of-Thought (CoT)
*Iteration*: Asked for direct JSON.
*Refinement*: Added step-by-step reasoning instructions (Extract -> Evaluate -> Decide) to ensure the model captures red flags before making a routing decision.

### 3. Defensive Guardrails
*Iteration*: Model occasionally returned "Sure, here is your JSON".
*Refinement*: Added "NO CONVERSATIONAL FLUFF", "NO HALLUCINATIONS", and enforced Native JSON mode to eliminate invalid wrappers and conversational filler.

## Sample Outputs
### 1. Routine Inquiry (Cloud)
**Input**: "I have a slight headache"
**Output**: `ROUTING: ROUTINE -> Routine primary care or self-care`

### 2. Emergency Case (Cloud)
**Input**: "Chest pain and trouble breathing"
**Output**: `ROUTING: CRITICAL -> Emergency Department`

### 3. Network Fallback (Cloud Timeout/Failure -> Local)
**Scenario**: Simulate cloud failure by invalidating keys.
**Result**: System catches `AuthenticationError`, triggers `call_local()`, and returns valid JSON from Ollama.

## Running the Engine
```bash
# Install dependencies
pip install -r requirements.txt

# Run with a patient message
python app.py "I have a persistent cough"
```
