"""Gemini behind `LLMClient`, using the official `google-genai` SDK.

Gemini is the default provider for extraction because its JSON mode is
schema-constrained rather than advisory: given `response_mime_type` and
`response_json_schema`, the API itself guarantees a parseable object in the
shape we asked for, which removes the single most common failure of an
LLM pipeline - a near-miss body that has to be repaired by hand.

Two things about this SDK are worth writing down, because both are easy to
get wrong and neither is obvious from the call site:

**The timeout is in milliseconds.** `HttpOptions.timeout` is an `int` of
milliseconds, so the project's 60-second budget is `60_000`. Passing `60`
would mean sixty milliseconds and fail every request.

**The SDK retries on its own, and we turn that off.** `google-genai` ships a
tenacity-based retry that fires on 408/429/5xx - exactly the statuses
`call_with_retries` handles. Left enabled, the two would compose: five SDK
attempts inside each of our four, with neither one aware of the rate limiter,
so a quota problem would become twenty unpaced requests. `attempts=1` makes
this module's retry loop the only one.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from typing import Any, Final

import httpx
import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from core.llm.base import (
    TIMEOUT_SECONDS,
    ApiFailure,
    LLMResponseError,
    RateLimiter,
    call_with_retries,
    json_schema_for,
    rpm_from_env,
    validate_json,
)

logger = logging.getLogger(__name__)

#: Network failures that never produced an HTTP response. `google-genai`
#: sends requests through `httpx2` by default, while the tests inject a plain
#: `httpx` client, so both families are listed.
_NETWORK_ERRORS: Final[tuple[type[BaseException], ...]] = (
    httpx.TransportError,
    httpx2.TransportError,
)
_TIMEOUT_ERRORS: Final[tuple[type[BaseException], ...]] = (
    httpx.TimeoutException,
    httpx2.TimeoutException,
)

#: Status recorded for a connection Gemini dropped without answering. It is
#: the same transient overload a 503 reports, just one the server failed to
#: put into words, so it gets the same retry.
DROPPED_CONNECTION_STATUS: Final[int] = 503

PROVIDER: Final[str] = "gemini"

#: Stable Flash-Lite, and the model the deprecated `gemini-2.5-flash` now
#: routes to. Chosen as the default because extraction runs on the free tier,
#: where the lite models are the ones that stay available; `GEMINI_MODEL`
#: overrides it when a stronger model is worth the quota.
DEFAULT_MODEL: Final[str] = "gemini-3.5-flash-lite"

#: Deliberately conservative. Google publishes free-tier limits per project
#: on the AI Studio rate-limit page rather than in the API docs, and they
#: change; pacing at 10/min is slow but never the reason a batch fails. Raise
#: `GEMINI_RPM` to whatever that page shows for the key in use.
DEFAULT_RPM: Final[int] = 10

#: Extraction is a reading task with one defensible answer, so sampling can
#: only invent variety we do not want. Zero also makes a re-run of the same
#: post reproducible, which the evaluation step depends on.
TEMPERATURE: Final[float] = 0.0

#: The JSON Schema keywords `response_json_schema` accepts, per the field's
#: own documentation in the SDK. Anything else is dropped rather than sent:
#: the API ignores most unknown keywords, but sending `minLength` or `default`
#: and having them silently ignored is worse than not sending them, because
#: it reads at the call site like a constraint that is being enforced.
_SUPPORTED_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        "$anchor",
        "$defs",
        "$id",
        "$ref",
        "additionalProperties",
        "anyOf",
        "description",
        "enum",
        "format",
        "items",
        "maxItems",
        "maximum",
        "minItems",
        "minimum",
        "oneOf",
        "prefixItems",
        "properties",
        "propertyOrdering",
        "required",
        "title",
        "type",
    }
)

#: Keywords whose value is a map of name -> schema.
_SCHEMA_MAPS: Final[frozenset[str]] = frozenset({"properties", "$defs"})
#: Keywords whose value is a list of schemas.
_SCHEMA_LISTS: Final[frozenset[str]] = frozenset({"anyOf", "oneOf", "prefixItems"})
#: Keywords whose value is itself a schema (`additionalProperties` may also be
#: a plain boolean, which is how pydantic writes `extra="forbid"`).
_SCHEMA_VALUES: Final[frozenset[str]] = frozenset({"items", "additionalProperties"})


def adapt_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Rewrite a pydantic JSON Schema into the subset Gemini accepts.

    Only two kinds of change happen here, and neither alters what the schema
    *means*:

    1. Unsupported keywords are dropped (see `_SUPPORTED_KEYWORDS`).
    2. A `$ref` that has siblings is wrapped. Gemini documents that "if `$ref`
       is set on a sub-schema, no other properties, except for those starting
       as a `$`, may be set" - but pydantic emits exactly that for an enum
       field with a description, which in `ExtractionResult` is `Round.type`
       and `outcome`. Dropping the description instead would throw away the
       field instructions, which are the part the model most needs, so the
       reference moves into a single-branch `anyOf` and the description stays
       beside it.

    This lives in the provider module rather than in `core/schema.py` because
    it is a fact about one vendor's API, not about the data (CLAUDE.md rule 4:
    the shape is defined once, and only there).
    """
    if not isinstance(schema, dict):
        return schema
    adapted: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in _SUPPORTED_KEYWORDS:
            continue
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            adapted[key] = {name: adapt_schema(sub) for name, sub in value.items()}
        elif key in _SCHEMA_LISTS and isinstance(value, list):
            adapted[key] = [adapt_schema(sub) for sub in value]
        elif key in _SCHEMA_VALUES and isinstance(value, dict):
            adapted[key] = adapt_schema(value)
        else:
            adapted[key] = value
    if "$ref" in adapted and any(not key.startswith("$") for key in adapted):
        adapted["anyOf"] = [{"$ref": adapted.pop("$ref")}]
    return adapted


def _classify(exc: BaseException) -> ApiFailure | None:
    """Turn a `google-genai` exception into an `ApiFailure`, or `None`.

    `errors.APIError` is the base of both `ClientError` (4xx) and
    `ServerError` (5xx) and carries the status as `.code`. A dropped
    connection is retried like a 503, and a timeout is failed without a
    retry (see the branches below). Anything else -
    a bad argument, a broken schema built in this repo - is a bug here and is
    left to propagate unchanged.
    """
    if isinstance(exc, _TIMEOUT_ERRORS):
        # Not retried (a 60-second timeout times four would quadruple the
        # worst case of a batch), but still classified, so the post is logged
        # as a failure and the batch carries on instead of crashing.
        return ApiFailure(status=None)
    if isinstance(exc, _NETWORK_ERRORS):
        # "Server disconnected without sending a response" arrives here, not
        # as an APIError. Left unclassified it escaped every handler and
        # killed a multi-hour extraction run, so treat it like a 503.
        return ApiFailure(status=DROPPED_CONNECTION_STATUS)
    if not isinstance(exc, errors.APIError):
        return None
    retry_after: float | None = None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        # Gemini does not document a Retry-After, but obeying one when it
        # arrives is free and strictly better than our guess.
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw:
            try:
                retry_after = float(raw)
            except (TypeError, ValueError):
                retry_after = None
    return ApiFailure(status=exc.code, retry_after=retry_after)


class GeminiClient:
    """`LLMClient` over `client.models.generate_content`.

    `httpx_client`, `limiter` and `sleep` exist for the tests: the SDK lets a
    custom httpx client be injected, which is how the test suite exercises
    real request/response handling - statuses, retries, bodies - without a
    network (CLAUDE.md: no network in tests).
    """

    provider = PROVIDER

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        rpm: int | None = None,
        timeout_seconds: float = TIMEOUT_SECONDS,
        httpx_client: httpx.Client | None = None,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model or os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
        self._limiter = limiter or RateLimiter(
            rpm if rpm is not None else rpm_from_env("GEMINI_RPM", DEFAULT_RPM)
        )
        self._sleep = sleep
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(timeout_seconds * 1000),  # the SDK wants milliseconds
                retry_options=types.HttpRetryOptions(attempts=1),  # see module docstring
                httpx_client=httpx_client,
            ),
        )

    def complete_json(
        self, system: str, user: str, schema: type[BaseModel]
    ) -> dict[str, Any]:
        """See `LLMClient.complete_json`."""
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=adapt_schema(json_schema_for(schema)),
            temperature=TEMPERATURE,
        )

        def _send() -> types.GenerateContentResponse:
            return self._client.models.generate_content(
                model=self.model, contents=user, config=config
            )

        response = call_with_retries(
            _send,
            provider=self.provider,
            model=self.model,
            classify=_classify,
            limiter=self._limiter,
            sleep=self._sleep,
        )
        text = response.text
        if text is None:
            # No text means the model produced no candidate: a safety block or
            # a truncation. The finish reason says which, and unlike the body
            # it is safe to put in a message.
            reason = _finish_reason(response)
            raise LLMResponseError(
                f"{self.provider} ({self.model}) returned no content "
                f"(finish reason: {reason})",
                provider=self.provider,
                model=self.model,
            )
        return validate_json(text, schema, provider=self.provider, model=self.model)


def _finish_reason(response: types.GenerateContentResponse) -> str:
    """Why the model stopped, as a short string for an error message."""
    candidates = response.candidates or []
    if not candidates:
        return "no candidates"
    return str(candidates[0].finish_reason or "unknown")
