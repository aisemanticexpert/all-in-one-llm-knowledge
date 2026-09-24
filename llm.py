"""llm.py - the tiny helper module used throughout this book.

Put this file in the root of your project folder. Every chapter does
`from llm import client, chat, MODEL` (and friends) so that model names
and the API client live in exactly one place.

Requires:  pip install "openai>=2" pydantic numpy python-dotenv
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # reads OPENAI_API_KEY (and optional overrides) from a .env file

# One client for the whole program. It already retries transient errors
# (429 rate limits, 5xx, timeouts) twice with exponential backoff.
client = OpenAI(max_retries=2, timeout=60)

# Model tiers (September 2026). Override any of them with environment variables.
CHEAP_MODEL = os.getenv("OPENAI_CHEAP_MODEL", "gpt-5.4-nano")   # fast, very cheap
MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")               # default workhorse
STRONG_MODEL = os.getenv("OPENAI_STRONG_MODEL", "gpt-6-sol")    # hardest tasks
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


def chat(messages, model: str = MODEL, **kwargs) -> str:
    """Send a list of chat messages and return the assistant's text reply."""
    if isinstance(messages, str):  # convenience: allow a plain string prompt
        messages = [{"role": "user", "content": messages}]
    response = client.chat.completions.create(model=model, messages=messages, **kwargs)
    return response.choices[0].message.content or ""


def embed(texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    """Return one embedding vector per input text."""
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]
