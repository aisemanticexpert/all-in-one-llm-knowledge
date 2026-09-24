# file: ch04_api/retry.py
import random
import time

import openai
from llm import chat

RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)


def chat_with_backoff(messages, attempts: int = 4, **kwargs) -> str:
    """Call chat(); on temporary errors wait 1s, 2s, 4s... then retry."""
    for attempt in range(attempts):
        try:
            return chat(messages, **kwargs)
        except RETRYABLE as err:
            if attempt == attempts - 1:
                raise  # out of attempts: let the caller decide
            wait = 2**attempt + random.random()  # jitter spreads out retries
            print(f"{type(err).__name__}; retrying in {wait:.1f}s")
            time.sleep(wait)
        except openai.BadRequestError:
            raise  # retrying a malformed request will never help
    raise RuntimeError("unreachable")
