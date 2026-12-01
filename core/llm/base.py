"""One shape for every LLM provider, so the provider stays a config value.

The pipeline asks a model to turn a messy interview post into the JSON that
`core/schema.py` describes, and the backend will later ask it to score and
reword a resume. Neither caller should care whose model answers. That matters
more here than it usually would: both providers are used on their free tiers,
which means quota exhaustion, a model being renamed, or a tier disappearing
are all ordinary events, and each of them should cost one environment
variable rather than a rewrite of the extraction step.

So the contract is deliberately narrow - one method, `complete_json` - and
everything a provider cannot do differently lives here instead of being
written twice:

**Validation is part of the contract, not the caller's problem.** A provider
in JSON mode returns a string that is *probably* the right shape. The caller
gets a `dict` that has been through the Pydantic model it asked for, so the
model's own repairs have already happened (an implausible year nulled, blank
strings collapsed) and a field name the model invented has already been
rejected. A client that returned raw JSON would push that work into every
call site, and the call sites would drift.

**Errors say which kind of failure happened.** `LLMTransportError` means the
provider never produced an answer and the same request might work later;
`LLMResponseError` means it answered with something that is not the agreed
shape, so retrying the identical prompt is unlikely to help; `LLMConfigError`
means the process is misconfigured and no request was attempted. The
extraction step treats those three very differently - wait, skip the post,
stop the run - and cannot tell them apart from a single exception type.

**No error here ever carries a prompt or a response.** This module will carry
resume text (CLAUDE.md rule 6), and an exception message is the easiest way
for that text to reach a log file, a crash reporter or a ticket. So messages
are built from the provider, the model, a status code and field *paths* -
never from the payload. For the same reason the retry log line says what
happened but never what was asked. The underlying SDK exception is chained
with `raise ... from`, which keeps the detail available in an interactive
traceback without putting it anywhere a logger will find it.
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

#: Hard ceiling on a single request. Extraction runs over thousands of posts
#: unattended, so a provider that stops answering must fail rather than hang
#: the batch forever. Sixty seconds is far more than a flash-class model needs
#: for one post and still bounds the worst case.
TIMEOUT_SECONDS: Final[float] = 60.0

#: One original attempt plus three retries. The point of retrying is to ride
#: out a per-minute quota window or a brief provider wobble; past about half a
#: minute of backoff the batch is better off failing this post and moving on,
#: because the next post will hit the same wall.
MAX_ATTEMPTS: Final[int] = 4

INITIAL_BACKOFF_SECONDS: Final[float] = 1.0
MAX_BACKOFF_SECONDS: Final[float] = 30.0
BACKOFF_BASE: Final[float] = 2.0

#: The window the requests-per-minute limit is measured over.
RATE_LIMIT_WINDOW_SECONDS: Final[float] = 60.0


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class LLMError(RuntimeError):
    """Anything that went wrong while asking a provider for JSON."""


class LLMConfigError(LLMError):
    """The provider could not be built: unknown name, or a missing API key.

    Separate from the two below because nothing was sent. This is a broken
    deployment, not a bad post, and a batch should stop on it immediately
    instead of logging the same failure once per post.
    """


class LLMTransportError(LLMError):
    """The provider did not return an answer.

    Carries the HTTP status when there was one, so a caller can tell a quota
    problem (429) from a provider outage (5xx) from a rejected request (4xx)
    without parsing a message.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str,
        status: int | None = None,
        attempts: int = 1,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.status = status
        self.attempts = attempts


class LLMResponseError(LLMError):
    """The provider answered, but not with the JSON that was asked for.

    Raised for a non-JSON body, an empty body, and a body that fails the
    Pydantic model. The message names the offending field paths and never
    their values, because a value may be a fragment of the input.
    """

    def __init__(self, message: str, *, provider: str, model: str) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model


# --------------------------------------------------------------------------
# The interface
# --------------------------------------------------------------------------


@runtime_checkable
class LLMClient(Protocol):
    """What the rest of the project is allowed to assume about a provider.

    A `Protocol` rather than a base class: the two implementations share no
    behaviour worth inheriting (one speaks to `google-genai`, the other to
    `groq`), and structural typing means a test double or a future provider
    needs no import from here to qualify.
    """

    #: Short provider name, as `get_client` accepts it. Used in log lines and
    #: in the extraction report, which records which model produced a row.
    provider: str

    #: The exact model id requests are sent to, resolved from the environment.
    #: Worth exposing because "which model extracted this?" is a question the
    #: evaluation step has to answer about rows already in the database.
    model: str

    def complete_json(
        self, system: str, user: str, schema: type[BaseModel]
    ) -> dict[str, Any]:
        """Ask the model to answer `user` as JSON matching `schema`.

        `system` carries the instructions, `user` the content to work on, and
        `schema` is a Pydantic model that does double duty: it is sent to the
        provider so the response is constrained, and it validates whatever
        comes back.

        Returns the validated result as a JSON-safe `dict`
        (`model_dump(mode="json")`), so callers may either use it directly or
        re-validate it into the model for free.

        Raises `LLMTransportError` when the provider never answered and
        `LLMResponseError` when the answer is not the agreed shape.
        """
        ...


# --------------------------------------------------------------------------
# Rate limiting
# --------------------------------------------------------------------------


class RateLimiter:
    """Allow at most `rpm` calls in any rolling window.

    Free tiers are measured per minute, and the failure mode without this is
    specific and wasteful: a batch loop is far faster than the quota, so it
    burns its whole minute's allowance in a second, then spends the rest of
    the minute collecting 429s and backing off. Pacing the requests in the
    first place turns that into a steady drip, and the retry loop stays for
    what it is actually for - the limits the provider applies that we cannot
    see, such as tokens per minute.

    The implementation is a deque of the instants requests were allowed at,
    which is enough for a single process: `pipeline/extract.py` is one
    process, and nothing here can know what another one is spending. The lock
    is held across the sleep on purpose. Callers of one limiter are competing
    for one quota, so serialising them is the behaviour we want, and it makes
    the wait fair in arrival order rather than a scramble.

    `monotonic` and `sleep` are injected so tests can drive a fake clock
    instead of actually waiting a minute.
    """

    def __init__(
        self,
        rpm: int,
        *,
        window_seconds: float = RATE_LIMIT_WINDOW_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._rpm = rpm
        self._window = window_seconds
        self._monotonic = monotonic
        self._sleep = sleep
        self._lock = threading.Lock()
        self._allowed_at: deque[float] = deque()

    @property
    def rpm(self) -> int:
        """The configured limit; 0 or less means no limiting."""
        return self._rpm

    def acquire(self) -> None:
        """Block until another request may be sent, then record it.

        Called once per HTTP attempt rather than once per `complete_json`,
        because a retry spends quota exactly like a first try does.
        """
        # A non-positive limit means "do not pace me": useful in tests, and
        # the honest reading of someone setting the variable to 0.
        if self._rpm <= 0:
            return
        with self._lock:
            while True:
                now = self._monotonic()
                while self._allowed_at and now - self._allowed_at[0] >= self._window:
                    self._allowed_at.popleft()
                if len(self._allowed_at) < self._rpm:
                    self._allowed_at.append(now)
                    return
                # The oldest request in the window is the one whose expiry
                # frees the next slot.
                wait = self._window - (now - self._allowed_at[0])
                logger.debug(
                    "rate limit reached (%d/min); waiting %.1fs", self._rpm, wait
                )
                self._sleep(max(wait, 0.0))


def rpm_from_env(name: str, default: int) -> int:
    """Read a requests-per-minute limit from the environment.

    Falls back to `default` on anything unparseable instead of raising: a
    typo in a rate limit should slow a batch down, not stop a deployment, and
    the warning says where to look.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s is not an integer; using the default of %d", name, default)
        return default


# --------------------------------------------------------------------------
# Retrying
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ApiFailure:
    """A provider's HTTP-level refusal, normalised across the two SDKs.

    `status` is the HTTP status, or `None` when the SDK raised something that
    never reached a response. `retry_after` is the provider's own instruction
    in seconds when it sent one - Groq does on a 429 - which beats our guess
    at a backoff every time.
    """

    status: int | None
    retry_after: float | None = None


T = TypeVar("T")

#: Statuses worth sending the same request again. 429 is the quota window
#: closing, 5xx is the provider's own fault, and 408 is a timeout at their
#: edge. Every other 4xx means the request itself is wrong (bad key, bad
#: model name, schema the provider will not accept) and would fail
#: identically forever.
_RETRYABLE_STATUSES: Final[frozenset[int]] = frozenset({408, 429})


def _is_retryable(status: int | None) -> bool:
    if status is None:
        return False
    return status in _RETRYABLE_STATUSES or 500 <= status < 600


def call_with_retries(
    operation: Callable[[], T],
    *,
    provider: str,
    model: str,
    classify: Callable[[BaseException], ApiFailure | None],
    limiter: RateLimiter,
    max_attempts: int = MAX_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[], float] = random.random,
) -> T:
    """Run `operation`, retrying it with exponential backoff on 429 and 5xx.

    `classify` is the provider-specific part: it turns that SDK's exception
    into an `ApiFailure`, or returns `None` for an exception that is not an
    HTTP failure at all. Those propagate untouched, because a `TypeError`
    from a wrong argument is a bug in this repo and wrapping it as a
    transport problem would hide it behind three pointless retries.

    The jitter is not decoration. Every post in a batch hits the same quota
    at the same moment, so a fixed backoff would line up every retry and
    rebuild the burst that caused the 429.
    """
    last_status: int | None = None
    for attempt in range(1, max_attempts + 1):
        limiter.acquire()
        try:
            return operation()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            failure = classify(exc)
            if failure is None:
                raise
            last_status = failure.status
            if not _is_retryable(failure.status) or attempt == max_attempts:
                raise LLMTransportError(
                    f"{provider} ({model}) failed with status {failure.status} "
                    f"after {attempt} attempt(s)",
                    provider=provider,
                    model=model,
                    status=failure.status,
                    attempts=attempt,
                ) from exc
            delay = _backoff_delay(attempt, failure.retry_after, jitter)
            # Status and timing only: the request body is never log material.
            logger.warning(
                "%s (%s) returned status %s on attempt %d/%d; retrying in %.1fs",
                provider,
                model,
                failure.status,
                attempt,
                max_attempts,
                delay,
            )
            sleep(delay)
    # Unreachable: the final attempt either returns or raises above. Kept so
    # the function has no implicit `None` return for a type checker to flag.
    raise LLMTransportError(
        f"{provider} ({model}) exhausted {max_attempts} attempt(s)",
        provider=provider,
        model=model,
        status=last_status,
        attempts=max_attempts,
    )


def _backoff_delay(
    attempt: int, retry_after: float | None, jitter: Callable[[], float]
) -> float:
    """How long to wait before attempt `attempt + 1`.

    A `Retry-After` is obeyed as given, without jitter, because it is the
    provider telling us when the window reopens; adding noise to it would
    either waste the wait or spend the retry too early.
    """
    if retry_after is not None and retry_after >= 0:
        return min(retry_after, MAX_BACKOFF_SECONDS)
    ceiling = min(INITIAL_BACKOFF_SECONDS * BACKOFF_BASE ** (attempt - 1), MAX_BACKOFF_SECONDS)
    # Half the window plus noise: still growing, but two callers that failed
    # together do not retry together.
    return ceiling * (0.5 + 0.5 * jitter())


# --------------------------------------------------------------------------
# Schema in, validated dict out
# --------------------------------------------------------------------------


def _summary_line(text: str) -> str:
    """Return just the first line of a description."""
    return text.strip().splitlines()[0].strip()


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """Render a Pydantic model as the JSON Schema to send to a provider.

    Pydantic fills an object's `description` from its class docstring, and in
    this project those docstrings are long: they explain to a developer why an
    enum has three values and which CLAUDE.md rule a field serves. Sending
    that to the model costs tokens and, worse, sets paragraphs of internal
    reasoning against the field instructions that were actually written for
    it. Only the summary line survives, which is the same bargain
    `core.schema.extraction_json_schema()` strikes for the prompt's copy of
    the schema - that function is hard-wired to `ExtractionResult`, so this is
    the equivalent for whichever model a caller passes in.

    Field descriptions are left exactly as they are written: they are the
    instructions, including when to answer `null`.
    """
    schema = model.model_json_schema()
    if "description" in schema:
        schema["description"] = _summary_line(schema["description"])
    for definition in schema.get("$defs", {}).values():
        if isinstance(definition, dict) and "description" in definition:
            definition["description"] = _summary_line(definition["description"])
    return schema


def validate_json(
    payload: str | None,
    schema: type[BaseModel],
    *,
    provider: str,
    model: str,
) -> dict[str, Any]:
    """Parse a provider's text answer and validate it against `schema`.

    Deliberately strict. There is no stripping of code fences, no hunting for
    the first `{`, no second attempt at a truncated object: both providers are
    asked for JSON by a parameter rather than by a polite request, so a body
    that is not JSON means the request was not honoured, and papering over it
    here would hide that from the extraction report.

    Every error path is written to leak nothing. `json.JSONDecodeError`
    stringifies with the surrounding text, and a pydantic `ValidationError`
    includes `input_value=...` for each bad field - both of which may be a
    piece of someone's resume. So the messages below are built from offsets
    and field paths only.
    """
    if payload is None or not payload.strip():
        raise LLMResponseError(
            f"{provider} ({model}) returned an empty response",
            provider=provider,
            model=model,
        )
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(
            f"{provider} ({model}) returned {len(payload)} characters that are "
            f"not valid JSON (parse failed at character {exc.pos})",
            provider=provider,
            model=model,
        ) from None  # the exception text quotes the payload; drop the chain
    if not isinstance(data, dict):
        raise LLMResponseError(
            f"{provider} ({model}) returned JSON of type "
            f"{type(data).__name__}, not an object",
            provider=provider,
            model=model,
        )
    try:
        validated = schema.model_validate(data)
    except ValidationError as exc:
        # Paths and error kinds, never values.
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['type']}"
            for error in exc.errors()
        )
        raise LLMResponseError(
            f"{provider} ({model}) returned JSON that does not match "
            f"{schema.__name__} ({problems})",
            provider=provider,
            model=model,
        ) from None  # pydantic's message embeds the offending values
    return validated.model_dump(mode="json")
