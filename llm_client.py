# llm_client.py - provider-agnostic OpenAI-compatible client.
# Prefers Token Harbor (DeepSeek V4.1 Flash); falls back to OpenRouter (NVIDIA Nemotron).
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def build_client(timeout: float = 4.0):
    """Return (client, model_name) choosing the best configured cloud provider."""
    th_key = os.getenv("TOKENHARBOR_API_KEY", "").strip()
    if th_key:
        client = OpenAI(
            api_key=th_key,
            base_url=os.getenv("TOKENHARBOR_BASE_URL", "https://tokenharbor.ai/v1"),
            timeout=timeout,
        )
        return client, os.getenv("TOKENHARBOR_MODEL", "deepseek-v4.1-flash:free")

    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if or_key:
        client = OpenAI(
            api_key=or_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            timeout=timeout,
            default_headers={
                "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", "https://afyaplus.health"),
                "X-Title": os.getenv("OPENROUTER_APP_TITLE", "AfyaPlus Health Assistant"),
            },
        )
        return client, os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")

    return None, None


def chat(system_prompt: str, user_message: str, temperature: float = 0.2, max_tokens: int = 300):
    client, model = build_client(timeout=10.0)
    if client is None:
        return "[offline] No Token Harbor or OpenRouter key configured. Set one in .env to call the model."
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content
