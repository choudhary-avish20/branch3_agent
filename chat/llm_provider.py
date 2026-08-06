"""
llm_provider.py

Shared LLM-calling abstraction used by outline.py, edit.py, script.py, and
backend/chat_agent.py -- lets each of those scripts support both Gemini
(cloud) and Ollama (local) behind the same Pydantic-schema-based
interface, so switching providers is a --provider flag, not a rewrite.

See EXPERIMENTS.md for why this exists and the comparison methodology it
supports (Track A: testing local LLMs against the existing Gemini
baseline across Phases 2, 3, 4, 8).

WHY A SHARED MODULE (unlike the small span-helpers duplicated across
edit.py/script.py/render.py): this logic is non-trivial enough, and needed
identically in four places, that duplicating it would mean any future fix
(a JSON-parsing edge case, a new provider) has to be replicated four times
correctly. The tiny span-helpers didn't meet that bar; this does.

Requires:
    pip install google-genai pydantic   (for --provider gemini)
    pip install ollama                   (for --provider ollama)
    Ollama running locally (`ollama serve`, usually auto-started by the
    Ollama app) with the target model pulled, e.g.:
        ollama pull qwen2.5:1.5b
        ollama pull qwen2.5-coder:7b
"""

import json
import os
from typing import Optional, Type

from pydantic import BaseModel

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "ollama": "phi4-mini:latest",
}

# Cached at module level so exactly ONE genai.Client() exists per process,
# reused across every call. Creating a fresh client per call caused
# "Cannot send a request, as the client has been closed" on the second
# request onward in chat_agent.py -- some versions of the google-genai SDK
# share an underlying connection pool/transport across Client() instances,
# and garbage-collecting the first client closed that shared resource out
# from under the next one. This bit both one-shot scripts (harmless there,
# since they only ever call it once) and the long-running FastAPI server
# (where it broke every request after the first) -- reuse fixes both.
_gemini_client = None
_gemini_client_key = None


def _get_gemini_client():
    global _gemini_client, _gemini_client_key
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_KEY")
    if _gemini_client is None or _gemini_client_key != key:
        from google import genai
        _gemini_client = genai.Client(api_key=key) if key else genai.Client()
        _gemini_client_key = key
    return _gemini_client


def generate_structured(
    prompt: str,
    schema: Type[BaseModel],
    provider: str = "gemini",
    model: Optional[str] = None,
) -> dict:
    """
    Calls the given provider with the given prompt, constrained to the
    given Pydantic schema's shape, and returns the parsed JSON dict.
    Callers never need to know which provider is actually running --
    same interface either way.
    """
    resolved_model = model or DEFAULT_MODELS.get(provider)
    if resolved_model is None:
        raise ValueError(f"Unknown provider '{provider}' and no --model given.")

    if provider == "gemini":
        return _call_gemini(prompt, schema, resolved_model)
    elif provider == "ollama":
        return _call_ollama(prompt, schema, resolved_model)
    else:
        raise ValueError(f"Unknown provider '{provider}'. Use 'gemini' or 'ollama'.")


def _call_gemini(prompt: str, schema: Type[BaseModel], model: str) -> dict:
    client = _get_gemini_client()
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": schema,
            },
        )
    except RuntimeError as err:
        if "client has been closed" not in str(err):
            raise
        global _gemini_client, _gemini_client_key
        _gemini_client = None
        _gemini_client_key = None
        client = _get_gemini_client()
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": schema,
            },
        )
    text = response.text
    if text is None:
        raise RuntimeError("Gemini returned no response text")
    return json.loads(text)


def _call_ollama(prompt: str, schema: Type[BaseModel], model: str) -> dict:
    """
    Ollama's Python client supports structured output natively via the
    `format` parameter, accepting a JSON schema -- Pydantic's
    `.model_json_schema()` produces exactly that, so the SAME schema
    classes used for Gemini work here unchanged.
    """
    import ollama

    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format=schema.model_json_schema(),
        )
    except ConnectionError as err:
        raise RuntimeError(
            "Couldn't reach Ollama -- is it running? (usually starts "
            "automatically with the Ollama app, or run `ollama serve`)"
        ) from err

    content = response["message"]["content"]
    return json.loads(content)