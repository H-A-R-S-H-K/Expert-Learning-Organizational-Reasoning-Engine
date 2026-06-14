"""Shared Groq LLM client and helpers."""
import os
import json
import time
from openai import OpenAI, RateLimitError
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("MODEL", "llama-3.1-8b-instant")  # single model for all calls
BASE_URL = "https://api.groq.com/openai/v1"

# cumulative seconds spent in rate-limit backoff sleeps, so callers can subtract it
# from wall-clock and measure true compute latency.
_SLEEP_TOTAL = 0.0


def sleep_elapsed() -> float:
    return _SLEEP_TOTAL


def get_client() -> OpenAI:
    # max_retries=0 so the SDK doesn't silently back off on 429s inside .create();
    # we handle (and time) all rate-limit backoff ourselves in chat_json.
    return OpenAI(base_url=BASE_URL, api_key=os.getenv("GROQ_API_KEY"), max_retries=0)


def chat_json(messages: list[dict], temperature: float = 0.2, client: OpenAI = None, model: str = None) -> dict:
    """Call the chat model with JSON response format, retrying on rate limits."""
    global _SLEEP_TOTAL
    client = client or get_client()
    model = model or MODEL
    for attempt in range(6):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            return json.loads(response.choices[0].message.content)
        except RateLimitError:
            if attempt == 5:
                raise
            wait = min(20 * (attempt + 1), 60)
            print(f"Rate limited, retrying in {wait}s...")
            _SLEEP_TOTAL += wait
            time.sleep(wait)
