# AfyaPlus Triage Engine Presentation

## 1. Business Alignment
*   **The Problem**: Patients send unstructured messages; clinical engines need structured data.
*   **The Solution**: A Python-based inference engine that translates natural language into validated JSON triage objects.
*   **Business Value**: Automates initial sorting, reduces clinical burden, and ensures high-risk cases are prioritized even during network outages.

## 2. Model Selection
*   **Cloud (GPT-4o-mini)**: High reasoning capability, low cost, fast inference for routine triage.
*   **Local (llama3.2)**: 100% offline capability, zero data egress for sensitive cases, zero latency for local edge deployment.

## 3. Risks & Constraints
*   **Hallucinations**: Mitigated via defensive guardrails and Chain-of-Thought prompting.
*   **Network Failure**: Solved via automated 4-second timeout and Ollama fallback.
*   **Liability**: Strictly non-diagnostic; provides routing suggestions, not clinical diagnoses.

## 4. Key Performance Metrics
*   **Cloud Latency**: 1.5s - 5.0s.
*   **Local Latency**: <3.0s on local hardware.
*   **Success Rate**: 100% valid JSON using Native JSON mode.
