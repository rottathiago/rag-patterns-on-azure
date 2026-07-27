"""
The Azure OpenAI client layer.

Everything that talks to a model goes through here. Centralising it buys us
four things that matter in production and are usually missing from samples:

  1. **Passwordless auth.** `DefaultAzureCredential` finds your identity from
     whatever is available: `az login` on your laptop, a managed identity in
     App Service or AKS, a workload identity in a pod, environment variables in
     CI. Same code everywhere, no secret in a `.env` to leak.

  2. **Retries that respect the server.** Azure OpenAI returns HTTP 429 when
     you exceed your tokens-per-minute quota, along with a `retry-after-ms`
     header telling you exactly how long to wait. Blind exponential backoff
     ignores that hint and either waits too long or hammers the service.

  3. **Content-filter handling.** Azure applies safety filters. A blocked
     request surfaces as an API error or an incomplete response. Both are normal
     operating conditions, not crashes, and both need a human-readable message.

  4. **Usage capture.** Every response carries a `usage` block. We record it so
     the CLI can print what each pattern actually cost.
"""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import openai
from openai import OpenAI

from arag.cache import EmbeddingCache
from arag.config import ConfigError, get_settings
from arag.telemetry import (
    GEN_AI_OPERATION_NAME,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_RESPONSE_FINISH_REASON,
    GEN_AI_SYSTEM,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    Usage,
    span,
)

# Entra ID scope for Azure OpenAI / Azure AI Foundry inference on the v1 surface.
AZURE_AI_SCOPE = "https://ai.azure.com/.default"

_CLIENT: OpenAI | None = None


class ContentFilterError(RuntimeError):
    """The request or response was blocked by Azure OpenAI's safety filters."""


class AzureAuthError(RuntimeError):
    """We could not obtain an Entra token. Almost always: you forgot `az login`."""


def get_client() -> OpenAI:
    """
    Build (once) the OpenAI client pointed at Azure's v1 API surface.

    Note we use the plain `OpenAI` class, not `AzureOpenAI`. On the v1 surface
    Azure speaks the same protocol as api.openai.com, so the only Azure-specific
    thing is the base URL and the bearer token. That also means no dated
    `api_version` string to keep updating.

    The `api_key` parameter accepts a *callable* — the SDK invokes it before
    each request. That is how token refresh works: `get_bearer_token_provider`
    caches a token and transparently renews it before expiry.
    """
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT

    settings = get_settings()
    settings.require_openai()

    if settings.use_entra_for_openai:
        try:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider

            token_provider = get_bearer_token_provider(DefaultAzureCredential(), AZURE_AI_SCOPE)
        except ImportError as exc:  # pragma: no cover - dependency is required
            raise ConfigError(
                "azure-identity is not installed. Run `uv sync` (or `pip install azure-identity`)."
            ) from exc
        credential: Any = token_provider
    else:
        credential = settings.azure_openai_api_key

    _CLIENT = OpenAI(
        base_url=settings.openai_base_url,
        api_key=credential,
        # We do our own retry loop below so we can honour `retry-after-ms` and
        # emit a trace event per attempt. Two competing retry layers would
        # multiply the wait times.
        max_retries=0,
        timeout=60.0,
    )
    return _CLIENT


def reset_client() -> None:
    """Test helper."""
    global _CLIENT
    _CLIENT = None


# ═══════════════════════════════════════════════════════════════════════════
#  Retry
# ═══════════════════════════════════════════════════════════════════════════


def _retry_after_seconds(exc: Exception, attempt: int) -> float:
    """
    Prefer the server's own advice, fall back to jittered exponential backoff.

    The jitter matters: without it, every worker that got throttled at the same
    moment retries at the same moment, and you throttle yourself again. This is
    the "thundering herd" problem, and adding randomness is the whole fix.
    """
    response = getattr(exc, "response", None)
    if response is not None:
        headers = getattr(response, "headers", {}) or {}
        for header in ("retry-after-ms", "x-ratelimit-reset-requests"):
            value = headers.get(header)
            if value:
                try:
                    seconds = float(value)
                    return seconds / 1000.0 if header.endswith("-ms") else seconds
                except ValueError:
                    pass
        value = headers.get("retry-after")
        if value:
            try:
                return float(value)
            except ValueError:
                pass
    return min(2.0**attempt, 30.0) * (0.5 + random.random())


def _is_content_filter(exc: Exception) -> bool:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        if body.get("code") == "content_filter":
            return True
        inner = body.get("error")
        if isinstance(inner, dict) and inner.get("code") == "content_filter":
            return True
    return "content_filter" in str(exc)


def _with_retries(operation: str, fn, max_attempts: int = 4):
    last: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except openai.RateLimitError as exc:
            last = exc
            delay = _retry_after_seconds(exc, attempt)
            time.sleep(delay)
        except openai.APIStatusError as exc:
            if _is_content_filter(exc):
                raise ContentFilterError(
                    f"Azure OpenAI content filter blocked this {operation} request. "
                    "This is expected behaviour for content that trips a safety "
                    "category — inspect the prompt, and remember that retrieved "
                    "documents are part of the prompt."
                ) from exc
            # 5xx is worth retrying; 4xx is a bug in our request.
            if exc.status_code >= 500 and attempt < max_attempts - 1:
                last = exc
                time.sleep(_retry_after_seconds(exc, attempt))
                continue
            raise
        except openai.APIConnectionError as exc:
            last = exc
            if attempt == max_attempts - 1:
                break
            time.sleep(_retry_after_seconds(exc, attempt))
        except Exception as exc:  # noqa: BLE001 - we re-raise below with context
            if "DefaultAzureCredential" in str(exc) or "CredentialUnavailable" in str(exc):
                raise AzureAuthError(
                    "Could not acquire an Entra ID token.\n"
                    "  - Locally: run `az login`.\n"
                    "  - Check you have the 'Cognitive Services OpenAI User' role "
                    "on the Azure OpenAI resource.\n"
                    "See docs/05-azure-setup.md."
                ) from exc
            raise

    raise RuntimeError(
        f"Azure OpenAI {operation} failed after {max_attempts} attempts: {last}"
    ) from last


# ═══════════════════════════════════════════════════════════════════════════
#  Chat
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class ResponseToolCall:
    """A function request returned by the Responses API."""

    call_id: str
    name: str
    arguments: str


@dataclass
class ChatResult:
    """What a Responses API call produced, plus what it cost."""

    content: str
    tool_calls: list[ResponseToolCall]
    output_items: list[dict[str, Any]]
    status: str
    usage: Usage

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


def _responses_tools(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten Chat Completions function schemas for the Responses API."""
    converted = []
    for tool in tools:
        function = tool["function"]
        converted.append({"type": "function", **function})
    return converted


def chat(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    tool_choice: str = "auto",
    max_output_tokens: int | None = None,
    usage: Usage | None = None,
) -> ChatResult:
    """
    One call to the Foundry Responses API.

    Conversation state is supplied explicitly in `messages`, including prior
    response output items and function-call outputs. `store=False` keeps that
    state in this process rather than relying on server-side response storage.
    """
    settings = get_settings()
    client = get_client()
    model = settings.azure_openai_chat_deployment

    request: dict[str, Any] = {
        "model": model,
        "input": list(messages),
        "store": False,
    }
    if tools:
        request["tools"] = _responses_tools(tools)
        request["tool_choice"] = tool_choice
    if max_output_tokens is not None:
        request["max_output_tokens"] = max_output_tokens

    with span(
        f"chat {model}",
        **{
            GEN_AI_SYSTEM: "az.ai.openai",
            GEN_AI_OPERATION_NAME: "chat",
            GEN_AI_REQUEST_MODEL: model,
        },
    ) as sp:
        response = _with_retries("response", lambda: client.responses.create(**request))
        incomplete_reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if response.status == "incomplete" and incomplete_reason == "content_filter":
            raise ContentFilterError(
                "The model's response was truncated by the Azure OpenAI content filter."
            )

        call_usage = Usage()
        call_usage.add_chat(response.usage)
        if usage is not None:
            merged = usage + call_usage
            usage.__dict__.update(merged.__dict__)

        sp.set_attribute(GEN_AI_USAGE_INPUT_TOKENS, call_usage.input_tokens)
        sp.set_attribute(GEN_AI_USAGE_OUTPUT_TOKENS, call_usage.output_tokens)
        sp.set_attribute(GEN_AI_RESPONSE_FINISH_REASON, response.status or "")

        tool_calls = [
            ResponseToolCall(
                call_id=item.call_id,
                name=item.name,
                arguments=item.arguments,
            )
            for item in response.output
            if item.type == "function_call"
        ]

        return ChatResult(
            content=response.output_text or "",
            tool_calls=tool_calls,
            output_items=[item.model_dump(exclude_none=True) for item in response.output],
            status=response.status or "completed",
            usage=call_usage,
        )


# ═══════════════════════════════════════════════════════════════════════════
#  Embeddings
# ═══════════════════════════════════════════════════════════════════════════

_CACHE: EmbeddingCache | None = None


def _cache() -> EmbeddingCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = EmbeddingCache()
    return _CACHE


def embed(texts: Sequence[str], *, usage: Usage | None = None) -> list[list[float]]:
    """
    Turn text into vectors, batching and caching along the way.

    A vector ("embedding") is a list of numbers positioning the text in a space
    where semantically similar text lands nearby. That is the entire trick
    behind vector search: to find relevant passages, embed the question and
    look for the nearest passage vectors.

    Two practical details this function handles that naive samples do not:
      - **Batching.** One request with 64 inputs is far cheaper in round-trips
        than 64 requests. The API returns results in input order.
      - **Caching.** Unchanged text is never re-embedded (see cache.py).
    """
    settings = get_settings()
    if not texts:
        return []

    cache = _cache()
    results: list[list[float] | None] = [cache.get(t) for t in texts]
    todo = [i for i, vector in enumerate(results) if vector is None]

    if todo:
        client = get_client()
        model = settings.azure_openai_embedding_deployment
        batch_size = 64

        for start in range(0, len(todo), batch_size):
            indices = todo[start : start + batch_size]
            batch = [texts[i] for i in indices]

            with span(
                f"embeddings {model}",
                **{
                    GEN_AI_SYSTEM: "az.ai.openai",
                    GEN_AI_OPERATION_NAME: "embeddings",
                    GEN_AI_REQUEST_MODEL: model,
                    "arag.batch_size": len(batch),
                },
            ):
                response = _with_retries(
                    "embeddings",
                    lambda b=batch: client.embeddings.create(
                        model=model,
                        input=b,
                        # Third-generation embedding models support shortening
                        # the vector ("Matryoshka" truncation). Smaller vectors
                        # mean less storage and faster search for a small recall
                        # cost — a real lever once your corpus is large.
                        dimensions=settings.embedding_dimensions,
                    ),
                )

            call_usage = Usage()
            call_usage.add_embedding(response.usage)
            if usage is not None:
                merged = usage + call_usage
                usage.__dict__.update(merged.__dict__)

            for offset, item in enumerate(response.data):
                index = indices[offset]
                results[index] = item.embedding
                cache.set(texts[index], item.embedding)

    return [vector for vector in results if vector is not None]


def embed_one(text: str, *, usage: Usage | None = None) -> list[float]:
    return embed([text], usage=usage)[0]


def cache_stats() -> str:
    return _cache().stats()
