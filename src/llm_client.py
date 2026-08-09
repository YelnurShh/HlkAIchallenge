"""
Stub LLM client kept for compatibility, but deterministic mode does not use
any external model or API.
"""
from __future__ import annotations
import json
import os
import re
import time

try:
    import openai
    APIConnectionError = getattr(openai, "APIConnectionError", None)
    APIError = getattr(openai, "APIError", None)
    RateLimitError = getattr(openai, "RateLimitError", None)
    ServiceUnavailableError = getattr(openai, "ServiceUnavailableError", None)
    APITimeoutError = getattr(openai, "APITimeoutError", None)
    if not isinstance(APIConnectionError, type) or not issubclass(APIConnectionError, BaseException):
        APIConnectionError = None
    if not isinstance(APIError, type) or not issubclass(APIError, BaseException):
        APIError = None
    if not isinstance(RateLimitError, type) or not issubclass(RateLimitError, BaseException):
        RateLimitError = None
    if not isinstance(ServiceUnavailableError, type) or not issubclass(ServiceUnavailableError, BaseException):
        ServiceUnavailableError = None
    if not isinstance(APITimeoutError, type) or not issubclass(APITimeoutError, BaseException):
        APITimeoutError = None
except Exception:
    openai = None
    APIConnectionError = APIError = RateLimitError = ServiceUnavailableError = APITimeoutError = None

try:
    import groq
    from groq import GroqError
    GroqTimeout = getattr(groq, "Timeout", None)
    if not isinstance(GroqTimeout, type) or not issubclass(GroqTimeout, BaseException):
        GroqTimeout = None
except Exception:
    groq = None
    GroqError = None
    GroqTimeout = None


def _get_llm_provider() -> str:
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if provider:
        if provider not in ("groq", "openai"):
            raise RuntimeError("LLM_PROVIDER must be 'groq' or 'openai'.")
        return provider
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    raise RuntimeError("No LLM provider configured: set GROQ_API_KEY, OPENAI_API_KEY, or LLM_PROVIDER.")


def _get_llm_model(provider: str | None = None) -> str:
    if model := os.environ.get("LLM_MODEL"):
        return model
    if provider is None:
        provider = _get_llm_provider()
    if provider == "groq":
        return os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
    return os.environ.get("OPENAI_MODEL", "gpt-4")


def _trim_groq_messages(messages: list[dict], max_total_chars: int = 9000) -> list[dict]:
    total_chars = sum(len(str(message.get("content", ""))) for message in messages)
    if total_chars <= max_total_chars:
        return messages

    system_message = messages[0]
    user_message = messages[-1]
    user_content = str(user_message.get("content", ""))
    available = max_total_chars - len(str(system_message.get("content", ""))) - 200
    if available <= 0:
        available = max_total_chars

    trimmed_content = user_content[:available].rstrip()
    trimmed_content += "\n\n[TRUNCATED: input exceeded Groq request size limit]"

    return [
        system_message,
        {"role": "user", "content": trimmed_content},
    ]


def _sanitize_json_response(content: str) -> str:
    if not content:
        return content
    content = content.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)```", content, re.MULTILINE)
    if fence_match:
        return fence_match.group(1).strip()
    return content


def call_json(system: str, user: str, max_tokens: int = 2000, temperature: float = 0.0,
              retries: int = 4, model: str | None = None) -> dict | list:
    mode = os.environ.get("USE_LLM", "off")
    if mode == "off":
        raise RuntimeError("LLM calls are disabled (USE_LLM=off).")

    provider = _get_llm_provider()
    model = model or _get_llm_model(provider)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    if provider == "groq":
        if groq is None:
            raise RuntimeError("GROQ provider selected but groq package is not installed.")
        client = groq.Groq()
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("LLM is enabled but OPENAI_API_KEY is not set.")
        if openai is None:
            raise RuntimeError("openai package is not installed. Install with 'pip install openai'")
        openai.api_key = api_key

    last_error: Exception | None = None
    content = ""
    if provider == "groq":
        max_tokens = min(int(max_tokens), 800)
        messages = _trim_groq_messages(messages)
    for attempt in range(1, retries + 1):
        try:
            if provider == "groq":
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                )
                content = resp.choices[0].message.content
            else:
                resp = openai.ChatCompletion.create(
                    model=model,
                    messages=messages,
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                )
                content = resp["choices"][0]["message"]["content"]
            parsed_content = _sanitize_json_response(content)
            return json.loads(parsed_content)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"LLM returned invalid JSON: {e}. Raw content: {content!r}") from e
        except Exception as e:
            if provider == "groq" and isinstance(e, GroqError):
                if getattr(e, "status_code", None) == 413 or "Request too large" in str(e) or "413" in str(e):
                    raise RuntimeError(f"LLM call failed due to Groq payload size limit: {e}") from e
            retry_exceptions = ()
            if provider == "groq":
                retry_exceptions = tuple(filter(None, (GroqError, GroqTimeout)))
            else:
                retry_exceptions = tuple(filter(None, (RateLimitError, APIConnectionError, ServiceUnavailableError, APITimeoutError, APIError)))
            if isinstance(e, retry_exceptions):
                last_error = e
                if attempt == retries:
                    raise RuntimeError(f"LLM call failed after {attempt} attempts: {e}") from e
                sleep_seconds = 2 ** attempt
                time.sleep(sleep_seconds)
                continue
            raise RuntimeError(f"LLM call failed: {e}") from e
    raise RuntimeError(f"LLM call failed after {retries} attempts") from last_error
