"""
Stub LLM client kept for compatibility, but deterministic mode does not use
any external model or API.
"""
from __future__ import annotations

def call_json(system: str, user: str, max_tokens: int = 2000, temperature: float = 0.0,
              retries: int = 4) -> dict | list:
    raise RuntimeError("LLM calls are disabled in deterministic mode.")
