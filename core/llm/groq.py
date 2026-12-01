"""Groq behind `LLMClient`, using the official `groq` SDK.

Groq is the fallback provider, and it earns its place by failing differently
from Gemini: a different company, a different quota, a different outage
window. When extraction stops because a free tier is exhausted, swapping
`--provider` is meant to be the whole fix.

The structured-output decision here is deliberate and worth recording,
because the SDK offers a stronger-looking option that this project cannot
use. Groq's `json_schema` response format has a `strict` mode that constrains
generation token by token, but it requires every property to appear in
`required` and `additionalProperties: false` on every object. `core/schema.py`
describes a post honestly: most fields are optional because most posts do not
mention a location, a CTC or an outcome. Satisfying `strict` would mean
rewriting that schema in flight on every request - a second, silent idea of
the data shape living in a provider adapter, which is the exact drift
CLAUDE.md rule 4 exists to prevent. So the schema is sent best-effort, as a
constraint the model is asked to honour, and the Pydantic model is the gate
that actually decides. A near-miss body therefore raises `LLMResponseError`
instead of being quietly accepted, which is the behaviour the extraction
report needs anyway.

Also note `max_retries=0`: the SDK retries 429 and 5xx twice by default,
which would sit inside this module's retry loop and bypass the rate limiter.
`call_with_retries` is the only retry.

Finally, and least obviously, this module clamps one of the SDK's own
loggers. See `_SDK_REQUEST_LOGGER` below: `groq._base_client` logs the entire
request body at DEBUG, prompt included, so any process that turns on debug
logging would write resume text to a log file without anyone choosing to.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from typing import Any, Final

import groq
import httpx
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

PROVIDER: Final[str] = "groq"

#: The cheapest and fastest of the models Groq documents as supporting the
#: `json_schema` response format. `GROQ_MODEL` overrides it.
DEFAULT_MODEL: Final[str] = "openai/gpt-oss-20b"

#: Groq's published limit for that model is 30 requests per minute (and 1,000
#: per day, which no rate limiter can help with - a batch simply has to fit).
DEFAULT_RPM: Final[int] = 30

#: See `core.llm.gemini.TEMPERATURE`: extraction is a reading task, and a
#: reproducible answer is worth more than a varied one.
TEMPERATURE: Final[float] = 0.0

#: `json_schema.name` is a label Groq echoes in errors; it rejects anything
#: that is not a plain identifier, so a model name is reduced to one.
_NAME_SAFE: Final[re.Pattern[str]] = re.compile(r"[^a-zA-Z0-9_-]+")

#: The SDK logger that prints `Request options: {... 'messages': [...] ...}`
#: at DEBUG - that is, the whole prompt.
_SDK_REQUEST_LOGGER: Final[str] = "groq._base_client"


def _silence_sdk_request_logging() -> None:
    """Stop the `groq` SDK from logging request bodies.

    CLAUDE.md rule 6 says resume text never reaches a log, and this client is
    what will carry it: the resume scorer and the tailoring endpoint both go
    through `complete_json`. The SDK undermines that at DEBUG level, where it
    dumps `json_data` - system prompt, user content and all - for every
    request. Nothing in this repo asks for that, but `logging.basicConfig(
    level=logging.DEBUG)` in a notebook or a debug run of the API is enough
    to turn it on, and by then the text is already on disk.

    So the level is pinned on that one logger, at import, rather than left to
    whatever the application configures later: an explicit level on a logger
    wins over the root configuration whenever that configuration happens,
    which a check at client-construction time would not. It is narrow on
    purpose - one third-party logger, one level, and the SDK's INFO and
    WARNING lines still come through. Anyone who genuinely needs the bodies
    (debugging against a recorded request, say) can lower it again
    deliberately, which is the point: this makes the leak a decision instead
    of an accident.

    The Gemini SDK was checked for the same behaviour and does not log
    request bodies at any level, so `core/llm/gemini.py` needs no equivalent.
    """
    logging.getLogger(_SDK_REQUEST_LOGGER).setLevel(logging.INFO)


_silence_sdk_request_logging()


def _classify(exc: BaseException) -> ApiFailure | None:
    """Turn a `groq` exception into an `ApiFailure`, or `None`.

    `groq.APIStatusError` is the base of every status-carrying error
    (`RateLimitError` for 429, `InternalServerError` for 5xx) and exposes
    `.status_code` plus the raw `httpx` response, which is where the
    documented `retry-after` header (in seconds, sent on 429s) comes from.

    A timeout or a dropped connection arrives as `APIConnectionError`, which
    has no status and so is not retried here: the issue's brief is 429 and
    5xx, and silently retrying a 60-second timeout would quadruple the worst
    case of a batch without being asked to.
    """
    if not isinstance(exc, groq.APIStatusError):
        return None
    retry_after: float | None = None
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        raw = headers.get("retry-after")
        if raw:
            try:
                retry_after = float(raw)
            except (TypeError, ValueError):
                retry_after = None
    return ApiFailure(status=exc.status_code, retry_after=retry_after)


class GroqClient:
    """`LLMClient` over `client.chat.completions.create`.

    `http_client`, `limiter` and `sleep` are test seams, as in
    `core.llm.gemini.GeminiClient`.
    """

    provider = PROVIDER

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        rpm: int | None = None,
        timeout_seconds: float = TIMEOUT_SECONDS,
        http_client: httpx.Client | None = None,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model or os.environ.get("GROQ_MODEL", "").strip() or DEFAULT_MODEL
        self._limiter = limiter or RateLimiter(
            rpm if rpm is not None else rpm_from_env("GROQ_RPM", DEFAULT_RPM)
        )
        self._sleep = sleep
        self._client = groq.Groq(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,  # see module docstring
            http_client=http_client,
        )

    def complete_json(
        self, system: str, user: str, schema: type[BaseModel]
    ) -> dict[str, Any]:
        """See `LLMClient.complete_json`."""
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": _NAME_SAFE.sub("_", schema.__name__),
                # Best effort, not token-constrained: see the module docstring.
                "strict": False,
                "schema": json_schema_for(schema),
            },
        }

        def _send() -> Any:
            return self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format=response_format,
                temperature=TEMPERATURE,
            )

        response = call_with_retries(
            _send,
            provider=self.provider,
            model=self.model,
            classify=_classify,
            limiter=self._limiter,
            sleep=self._sleep,
        )
        choices = response.choices or []
        if not choices:
            raise LLMResponseError(
                f"{self.provider} ({self.model}) returned no choices",
                provider=self.provider,
                model=self.model,
            )
        # `content` is None when the model refused or was cut off; the empty
        # case is reported by validate_json, which also keeps the body out of
        # the message.
        return validate_json(
            choices[0].message.content,
            schema,
            provider=self.provider,
            model=self.model,
        )
