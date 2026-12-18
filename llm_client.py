# llm_client.py - provider-agnostic OpenAI-compatible client.
# Prefers Token Harbor (DeepSeek V4.1 Flash) to avoid rate limits; falls back to OpenRouter.
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def build_client():
    """Return (client, model_name) choosing the best configured provider.
    Returns (None, None) if no key is configured, so offline parts still run."""
    th_key = os.getenv("TOKENHARBOR_API_KEY")
    if th_key:
        client = OpenAI(
            api_key=th_key,
            base_url=os.getenv("TOKENHARBOR_BASE_URL", "https://tokenharbor.ai/v1"),
        )
        return client, os.getenv("TOKENHARBOR_MODEL", "deepseek-v4.1-flash")

    or_key = os.getenv("OPENROUTER_API_KEY")
    if or_key:
        client = OpenAI(
            api_key=or_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            default_headers={
                "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", "https://afyaplus.health"),
                "X-Title": os.getenv("OPENROUTER_APP_TITLE", "AfyaPlus Health Assistant"),
            },
        )
        return client, os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")

    return None, None


def chat(system_prompt: str, user_message: str, temperature: float = 0.2, max_tokens: int = 300):
    """Send one system+user message pair. Returns the assistant text, or a clear message
    if no provider is configured."""
    client, model = build_client()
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
