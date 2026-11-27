"""Thin wrapper around the Anthropic API shared by both apps."""
import os
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")


def get_client():
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    import anthropic
    return anthropic.Anthropic(api_key=key)


def ask_llm(system: str, messages: list, max_tokens: int = 900) -> str | None:
    """Returns the model's text, or None if no API key / call failed."""
    client = get_client()
    if client is None:
        return None
    try:
        resp = client.messages.create(
            model=MODEL, max_tokens=max_tokens, system=system, messages=messages
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()
    except Exception as e:  # network, quota, bad key...
        return f"[LLM error: {e}]"
