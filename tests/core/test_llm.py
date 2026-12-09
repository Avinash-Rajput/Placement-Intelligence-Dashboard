"""Tests for the provider clients.

Everything here is mocked at the HTTP layer rather than at the SDK boundary.
Both SDKs accept a custom `httpx` client, so the tests drive a
`httpx.MockTransport` and the real `google-genai` and `groq` code runs: their
request building, their status-to-exception mapping and their response
parsing. Patching `generate_content` instead would have tested the mock, and
would have gone green the day either SDK renamed a parameter - which is the
failure this file most needs to catch, since both vendors move fast and
neither API is pinned by anything but the version in requirements.txt.

No test reaches the network (CLAUDE.md), no test holds an API key, and the
two live tests at the bottom are skipped unless `RUN_LIVE=1` is set.

Three concerns drive the cases:

* the happy path must return data that has been through `core/schema.py`, not
  whatever the model said;
* a 429 or a 5xx must be retried, and anything else must not be;
* nothing - not an exception message, not a log line - may carry the prompt
  or the response body, because the same client will later be handed resume
  text (CLAUDE.md rule 6).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import groq._base_client
import httpx
import httpx2
import pytest

from core.llm import API_KEY_VARIABLES, PROVIDERS, LLMConfigError, get_client
from core.llm.base import (
    MAX_ATTEMPTS,
    LLMClient,
    LLMResponseError,
    LLMTransportError,
    RateLimiter,
    _backoff_delay,
    json_schema_for,
    rpm_from_env,
    validate_json,
)
from core.llm.gemini import GeminiClient, adapt_schema
from core.llm.gemini import _classify as gemini_classify
from core.llm.groq import _SDK_REQUEST_LOGGER, GroqClient
from core.schema import ExtractionResult

# --------------------------------------------------------------------------
# A post as a model might answer about it, with three things wrong with it on
# purpose: a padded company name, a two-digit year, and a CTC in rupees. All
# three are things core/schema.py is supposed to fix or null, which is how
# these tests prove the client validates rather than just parses.
# --------------------------------------------------------------------------

MODEL_ANSWER: dict[str, Any] = {
    "is_interview_experience": True,
    "company": "  Infosys  ",
    "role": "System Engineer",
    "year": 23,
    "experience_level": "fresher",
    "rounds": [
        {
            "name": "Round 1",
            "type": "coding",
            "topics": ["DP", "dp"],
            "questions": ["Find the longest common subsequence"],
            "difficulty": "medium",
        }
    ],
    "overall_difficulty": None,
    "outcome": "selected",
    "skills_mentioned": ["Java", "  "],
    "ctc_lpa": 600000,
    "ctc_text": "6 LPA",
    "location": None,
    "confidence": 0.8,
}

#: Stand-in for text that must never leave this process. Any test that greps
#: a message or a log for a leak looks for this string.
SECRET_PROMPT = "Rohit Sharma, rohit@example.com, built a payments service at Acme"


# --------------------------------------------------------------------------
# Transport doubles
# --------------------------------------------------------------------------


class FakeApi:
    """A queue of canned HTTP responses, plus the requests that arrived.

    The last response repeats once the queue runs dry, which keeps a
    "fails every time" test from having to spell out `MAX_ATTEMPTS` copies of
    the same 503.
    """

    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = responses
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self._responses) - 1)
        return self._responses[index]

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def body(self, index: int = 0) -> dict[str, Any]:
        """The JSON the SDK actually put on the wire for request `index`."""
        return json.loads(self.requests[index].content)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def gemini_ok(payload: Any, *, finish_reason: str = "STOP") -> httpx.Response:
    """A 200 shaped like `generateContent`, carrying `payload` as the text."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"parts": [{"text": text}], "role": "model"},
                    "finishReason": finish_reason,
                }
            ]
        },
    )


def gemini_empty(finish_reason: str = "SAFETY") -> httpx.Response:
    """A 200 with a candidate but no text, as a safety block looks."""
    return httpx.Response(
        200, json={"candidates": [{"content": {"role": "model"}, "finishReason": finish_reason}]}
    )


def gemini_error(status: int, **headers: str) -> httpx.Response:
    return httpx.Response(
        status,
        headers=headers,
        json={"error": {"code": status, "message": "upstream said no", "status": "ERROR"}},
    )


def groq_ok(payload: Any) -> httpx.Response:
    """A 200 shaped like `chat.completions.create`."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def groq_error(status: int, **headers: str) -> httpx.Response:
    return httpx.Response(
        status, headers=headers, json={"error": {"message": "upstream said no"}}
    )


class Clock:
    """A fake clock: time only moves when something sleeps on it."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def build_gemini(api: FakeApi, clock: Clock | None = None) -> GeminiClient:
    """A Gemini client wired to `api`, paced by nothing and sleeping on `clock`."""
    clock = clock or Clock()
    return GeminiClient(
        api_key="not-a-real-key",
        model="gemini-3.5-flash-lite",
        httpx_client=api.client(),
        limiter=RateLimiter(0),
        sleep=clock.sleep,
    )


def build_groq(api: FakeApi, clock: Clock | None = None) -> GroqClient:
    clock = clock or Clock()
    return GroqClient(
        api_key="not-a-real-key",
        model="openai/gpt-oss-20b",
        http_client=api.client(),
        limiter=RateLimiter(0),
        sleep=clock.sleep,
    )


# --------------------------------------------------------------------------
# The interface
# --------------------------------------------------------------------------


def test_both_clients_satisfy_the_protocol() -> None:
    """A swap of providers must not need a change at the call site."""
    api = FakeApi([gemini_ok(MODEL_ANSWER)])
    assert isinstance(build_gemini(api), LLMClient)
    assert isinstance(build_groq(FakeApi([groq_ok(MODEL_ANSWER)])), LLMClient)


# --------------------------------------------------------------------------
# Happy path: the answer comes back validated, not raw
# --------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_the_answer_is_validated_through_the_schema(provider: str) -> None:
    if provider == "gemini":
        api = FakeApi([gemini_ok(MODEL_ANSWER)])
        result = build_gemini(api).complete_json("sys", "post text", ExtractionResult)
    else:
        api = FakeApi([groq_ok(MODEL_ANSWER)])
        result = build_groq(api).complete_json("sys", "post text", ExtractionResult)

    # Stripped, not as the model wrote it.
    assert result["company"] == "Infosys"
    # A two-digit year is not a year: schema.py nulls it rather than guessing 2023.
    assert result["year"] is None
    # 600000 is rupees, not LPA, and is dropped instead of rescaled.
    assert result["ctc_lpa"] is None
    assert result["ctc_text"] == "6 LPA"
    # Repeats and blanks are gone; the first spelling survives.
    assert result["rounds"][0]["topics"] == ["DP"]
    assert result["skills_mentioned"] == ["Java"]
    # JSON-safe: enums come back as their values, so the dict can be written
    # to a .jsonl file without further conversion.
    assert result["outcome"] == "selected"
    assert result["rounds"][0]["type"] == "coding"
    # And it still re-validates, which is what the pipeline will do with it.
    assert ExtractionResult.model_validate(result).confidence == 0.8
    assert api.call_count == 1


def test_gemini_asks_for_json_with_the_adapted_schema() -> None:
    """The request must carry the JSON mime type and a schema Gemini accepts."""
    api = FakeApi([gemini_ok(MODEL_ANSWER)])
    build_gemini(api).complete_json("be careful", "post text", ExtractionResult)

    body = api.body()
    config = body["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["temperature"] == 0.0
    schema = config["responseJsonSchema"]
    assert schema["properties"]["company"]["description"]
    assert body["systemInstruction"]["parts"][0]["text"] == "be careful"
    # Keywords Gemini documents as unsupported are not sent at all.
    rendered = json.dumps(schema)
    assert "minLength" not in rendered
    assert '"default"' not in rendered


def test_groq_asks_for_the_schema_by_name_without_strict_mode() -> None:
    """Strict mode would require rewriting core/schema.py's optional fields."""
    api = FakeApi([groq_ok(MODEL_ANSWER)])
    build_groq(api).complete_json("be careful", "post text", ExtractionResult)

    body = api.body()
    response_format = body["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "ExtractionResult"
    assert response_format["json_schema"]["strict"] is False
    assert response_format["json_schema"]["schema"]["properties"]["ctc_lpa"]
    assert [message["role"] for message in body["messages"]] == ["system", "user"]


def test_the_schema_sent_keeps_field_instructions_but_drops_class_rationale() -> None:
    """Field descriptions are the prompt; class docstrings are for developers."""
    schema = json_schema_for(ExtractionResult)
    # One line of the class docstring, not its eleven paragraphs.
    assert schema["description"] == "What the LLM must return for a single post."
    assert "\n" not in schema["description"]
    assert "CLAUDE.md" not in json.dumps(schema)
    # The instruction that matters most - when to answer null - is untouched.
    assert "Null when the post never names one." in schema["properties"]["company"]["description"]


def test_adapt_schema_leaves_no_ref_with_siblings() -> None:
    """Gemini rejects a `$ref` that carries anything but `$`-prefixed keys."""
    adapted = adapt_schema(json_schema_for(ExtractionResult))
    offenders: list[str] = []

    def walk(node: Any, path: str = "$") -> None:
        if isinstance(node, dict):
            if "$ref" in node and any(not key.startswith("$") for key in node):
                offenders.append(path)
            for key, value in node.items():
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]")

    walk(adapted)
    assert offenders == []
    # The description that shared the $ref's level is kept, not dropped.
    outcome = adapted["properties"]["outcome"]
    assert outcome["anyOf"] == [{"$ref": "#/$defs/Outcome"}]
    assert "not a guess" in outcome["description"]


# --------------------------------------------------------------------------
# Retrying
# --------------------------------------------------------------------------


@pytest.mark.parametrize("status", [429, 500, 503])
def test_gemini_retries_then_succeeds(status: int) -> None:
    clock = Clock()
    api = FakeApi([gemini_error(status), gemini_ok(MODEL_ANSWER)])
    result = build_gemini(api, clock).complete_json("sys", "post text", ExtractionResult)

    assert result["company"] == "Infosys"
    assert api.call_count == 2
    assert len(clock.slept) == 1
    assert 0 < clock.slept[0] <= 1.0  # first backoff, jittered


def test_groq_obeys_a_retry_after_header() -> None:
    """The provider's own number beats our guess at a backoff."""
    clock = Clock()
    api = FakeApi([groq_error(429, **{"retry-after": "7"}), groq_ok(MODEL_ANSWER)])
    build_groq(api, clock).complete_json("sys", "post text", ExtractionResult)

    assert clock.slept == [7.0]


class FlakyApi(FakeApi):
    """A `FakeApi` whose queue may hold exceptions, raised in place of a response.

    A dropped connection or a timeout never produces an HTTP response, so the
    only way to exercise it is for the transport itself to raise.
    """

    def __init__(self, outcomes: list[httpx.Response | BaseException]) -> None:
        super().__init__([])
        self._outcomes = outcomes

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        outcome = self._outcomes[min(len(self.requests) - 1, len(self._outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_gemini_retries_a_dropped_connection() -> None:
    # The failure that crashed a multi-hour extraction run on 9 Dec 2026.
    clock = Clock()
    api = FlakyApi(
        [
            httpx.RemoteProtocolError("Server disconnected without sending a response."),
            gemini_ok(MODEL_ANSWER),
        ]
    )
    result = build_gemini(api, clock).complete_json("sys", "post text", ExtractionResult)

    assert result["company"] == "Infosys"
    assert api.call_count == 2
    assert len(clock.slept) == 1


def test_gemini_gives_up_on_a_connection_that_keeps_dropping() -> None:
    clock = Clock()
    api = FlakyApi([httpx.ConnectError("connection refused")])

    with pytest.raises(LLMTransportError) as caught:
        build_gemini(api, clock).complete_json("sys", "post text", ExtractionResult)

    assert caught.value.status == 503
    assert api.call_count == MAX_ATTEMPTS


def test_gemini_fails_a_timeout_without_retrying() -> None:
    # Classified, so extract.py logs the post and moves on, but not retried.
    clock = Clock()
    api = FlakyApi([httpx.ReadTimeout("timed out")])

    with pytest.raises(LLMTransportError) as caught:
        build_gemini(api, clock).complete_json("sys", "post text", ExtractionResult)

    assert caught.value.status is None
    assert api.call_count == 1
    assert clock.slept == []


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (httpx2.RemoteProtocolError("Server disconnected without sending a response."), 503),
        (httpx2.ConnectError("connection refused"), 503),
        (httpx2.ReadTimeout("timed out"), None),
    ],
)
def test_gemini_classifies_httpx2_network_errors(exc: BaseException, status: int | None) -> None:
    # Production requests go through httpx2, which the injected test client
    # above does not; this pins the classification for that path too.
    failure = gemini_classify(exc)
    assert failure is not None
    assert failure.status == status


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_a_persistent_5xx_gives_up_after_max_attempts(provider: str) -> None:
    clock = Clock()
    if provider == "gemini":
        api = FakeApi([gemini_error(503)])
        client: Any = build_gemini(api, clock)
    else:
        api = FakeApi([groq_error(503)])
        client = build_groq(api, clock)

    with pytest.raises(LLMTransportError) as caught:
        client.complete_json("sys", "post text", ExtractionResult)

    assert caught.value.status == 503
    assert caught.value.attempts == MAX_ATTEMPTS
    assert api.call_count == MAX_ATTEMPTS
    assert len(clock.slept) == MAX_ATTEMPTS - 1
    # Backoff grows; it does not hammer.
    assert clock.slept == sorted(clock.slept)


@pytest.mark.parametrize("provider", ["gemini", "groq"])
@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_a_client_error_is_not_retried(provider: str, status: int) -> None:
    """A bad key or an unknown model fails the same way forever."""
    clock = Clock()
    if provider == "gemini":
        api = FakeApi([gemini_error(status)])
        client: Any = build_gemini(api, clock)
    else:
        api = FakeApi([groq_error(status)])
        client = build_groq(api, clock)

    with pytest.raises(LLMTransportError) as caught:
        client.complete_json("sys", "post text", ExtractionResult)

    assert caught.value.status == status
    assert caught.value.attempts == 1
    assert api.call_count == 1
    assert clock.slept == []


def test_backoff_grows_and_is_capped() -> None:
    """Without jitter the sequence is 0.5, 1, 2, 4 ... up to the ceiling."""
    no_jitter = lambda: 0.0  # noqa: E731 - one-line stub reads better inline
    delays = [_backoff_delay(attempt, None, no_jitter) for attempt in range(1, 8)]
    assert delays[:4] == [0.5, 1.0, 2.0, 4.0]
    assert delays == sorted(delays)
    assert max(delays) <= 30.0
    # A Retry-After is obeyed as sent, not jittered, but still capped.
    assert _backoff_delay(1, 3.0, no_jitter) == 3.0
    assert _backoff_delay(1, 9999.0, no_jitter) == 30.0


# --------------------------------------------------------------------------
# Answers that are not the agreed shape
# --------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_a_non_json_body_raises_without_quoting_it(provider: str) -> None:
    """The body may be a fragment of a resume, so it cannot reach a message."""
    body = f"I'm sorry, I can't help with that. {SECRET_PROMPT}"
    if provider == "gemini":
        client: Any = build_gemini(FakeApi([gemini_ok(body)]))
    else:
        client = build_groq(FakeApi([groq_ok(body)]))

    with pytest.raises(LLMResponseError) as caught:
        client.complete_json("sys", SECRET_PROMPT, ExtractionResult)

    message = str(caught.value)
    assert "not valid JSON" in message
    assert SECRET_PROMPT not in message
    # Nor may it hide in a chained traceback. The JSONDecodeError still holds
    # the document on `.doc`, so what matters is that the chain is suppressed:
    # `traceback` honours that flag, so a crash reporter prints our message
    # alone.
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_a_schema_violation_names_the_field_but_not_the_value(provider: str) -> None:
    """A field path is safe to report; the value that filled it is not."""
    answer = dict(MODEL_ANSWER, confidence=None, role=SECRET_PROMPT)
    if provider == "gemini":
        client: Any = build_gemini(FakeApi([gemini_ok(answer)]))
    else:
        client = build_groq(FakeApi([groq_ok(answer)]))

    with pytest.raises(LLMResponseError) as caught:
        client.complete_json("sys", "post text", ExtractionResult)

    message = str(caught.value)
    assert "ExtractionResult" in message
    assert "confidence" in message
    assert SECRET_PROMPT not in message
    # pydantic's own message embeds `input_value=...` for every bad field,
    # which here would be the resume line itself.
    assert SECRET_PROMPT not in "".join(str(arg) for arg in caught.value.args)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_an_invented_field_is_rejected(provider: str) -> None:
    """`extra="forbid"` is the point: a misspelled field must not vanish."""
    answer = dict(MODEL_ANSWER, compensation="6 LPA")
    if provider == "gemini":
        client: Any = build_gemini(FakeApi([gemini_ok(answer)]))
    else:
        client = build_groq(FakeApi([groq_ok(answer)]))

    with pytest.raises(LLMResponseError, match="compensation"):
        client.complete_json("sys", "post text", ExtractionResult)


def test_gemini_reports_a_blocked_answer_as_a_response_error() -> None:
    """No candidate text is not a transport problem: retrying changes nothing."""
    client = build_gemini(FakeApi([gemini_empty("SAFETY")]))
    with pytest.raises(LLMResponseError, match="SAFETY"):
        client.complete_json("sys", "post text", ExtractionResult)


def test_an_empty_body_is_reported_as_empty() -> None:
    with pytest.raises(LLMResponseError, match="empty response"):
        validate_json("   ", ExtractionResult, provider="gemini", model="m")


def test_a_json_array_is_not_an_object() -> None:
    with pytest.raises(LLMResponseError, match="not an object"):
        validate_json("[]", ExtractionResult, provider="gemini", model="m")


# --------------------------------------------------------------------------
# Nothing logs a prompt
# --------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_the_prompt_never_reaches_the_log(
    provider: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The retry path is the chattiest one, so it is the one to check."""
    caplog.set_level(logging.DEBUG)
    if provider == "gemini":
        api = FakeApi([gemini_error(429), gemini_ok(MODEL_ANSWER)])
        client: Any = build_gemini(api)
    else:
        api = FakeApi([groq_error(429), groq_ok(MODEL_ANSWER)])
        client = build_groq(api)

    client.complete_json(f"Extract this: {SECRET_PROMPT}", SECRET_PROMPT, ExtractionResult)

    logged = caplog.text
    assert SECRET_PROMPT not in logged
    assert "rohit@example.com" not in logged
    # It does say what happened, which is the whole point of the line.
    assert "429" in logged
    assert "retrying" in logged


def test_the_groq_sdk_cannot_log_request_bodies() -> None:
    """The clamp in core/llm/groq.py is load-bearing, so pin what it relies on.

    `groq._base_client` logs `json_data` - the whole prompt - at DEBUG, and
    guards it with `log.isEnabledFor(DEBUG)`, so pinning the level means the
    body is never even formatted. Two things could quietly undo that: a
    version bump that renames the logger, and someone deleting the clamp as
    dead code. The first assertion catches the rename by reading the logger
    the SDK actually uses rather than trusting the name in our constant; the
    second catches the deletion.
    """
    assert groq._base_client.log.name == _SDK_REQUEST_LOGGER

    sdk_logger = logging.getLogger(_SDK_REQUEST_LOGGER)
    assert sdk_logger.level == logging.INFO
    # Even with the root logger wide open, the body line cannot be emitted.
    root_level = logging.getLogger().level
    try:
        logging.getLogger().setLevel(logging.DEBUG)
        assert not sdk_logger.isEnabledFor(logging.DEBUG)
    finally:
        logging.getLogger().setLevel(root_level)


# --------------------------------------------------------------------------
# Rate limiting
# --------------------------------------------------------------------------


def test_the_limiter_paces_requests_into_the_window() -> None:
    """Two per minute means the third call waits for the first to age out."""
    clock = Clock()
    limiter = RateLimiter(2, monotonic=clock.monotonic, sleep=clock.sleep)
    limiter.acquire()
    clock.now = 10.0
    limiter.acquire()
    assert clock.slept == []

    limiter.acquire()
    # The first call was at t=0, so the window frees at t=60.
    assert clock.slept == [50.0]
    assert clock.now == 60.0


def test_the_limiter_forgets_requests_older_than_the_window() -> None:
    clock = Clock()
    limiter = RateLimiter(1, monotonic=clock.monotonic, sleep=clock.sleep)
    limiter.acquire()
    clock.now = 61.0
    limiter.acquire()
    assert clock.slept == []


def test_a_non_positive_limit_does_not_pace() -> None:
    """0 is the honest reading of "do not limit me", and what tests use."""
    clock = Clock()
    limiter = RateLimiter(0, monotonic=clock.monotonic, sleep=clock.sleep)
    for _ in range(100):
        limiter.acquire()
    assert clock.slept == []


def test_every_attempt_spends_quota() -> None:
    """A retry is a request: pacing that ignored retries would not pace."""
    clock = Clock()
    api = FakeApi([gemini_error(429), gemini_ok(MODEL_ANSWER)])
    client = GeminiClient(
        api_key="not-a-real-key",
        model="gemini-3.5-flash-lite",
        httpx_client=api.client(),
        limiter=RateLimiter(1, monotonic=clock.monotonic, sleep=clock.sleep),
        sleep=clock.sleep,
    )
    client.complete_json("sys", "post text", ExtractionResult)
    # One backoff sleep, plus the limiter holding the retry back for the rest
    # of the minute the first attempt consumed.
    assert len(clock.slept) == 2
    assert max(clock.slept) > 30.0


def test_rpm_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_RPM", "15")
    assert rpm_from_env("GEMINI_RPM", 10) == 15
    monkeypatch.setenv("GEMINI_RPM", "  ")
    assert rpm_from_env("GEMINI_RPM", 10) == 10
    monkeypatch.delenv("GEMINI_RPM")
    assert rpm_from_env("GEMINI_RPM", 10) == 10


def test_an_unparseable_rpm_falls_back_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A typo in a rate limit should slow a batch, not stop a deployment."""
    monkeypatch.setenv("GROQ_RPM", "thirty")
    caplog.set_level(logging.WARNING)
    assert rpm_from_env("GROQ_RPM", 30) == 30
    assert "GROQ_RPM" in caplog.text


# --------------------------------------------------------------------------
# get_client
# --------------------------------------------------------------------------


def test_get_client_reads_the_key_for_the_provider_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    client = get_client("groq")
    assert client.provider == "groq"
    assert client.model == "openai/gpt-oss-20b"
    # Case and stray whitespace are a CLI flag's problem, not the caller's.
    assert get_client("  GROQ  ").provider == "groq"


def test_get_client_explains_a_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for provider in PROVIDERS:
        monkeypatch.delenv(f"{provider.upper()}_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        get_client("gemini")


def test_get_client_rejects_an_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    with pytest.raises(LLMConfigError, match="unknown LLM provider"):
        get_client("openai")


def test_the_model_can_be_overridden_per_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """The evaluation step compares two models inside one run."""
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    assert get_client("groq").model == "openai/gpt-oss-120b"
    assert get_client("groq", model="qwen/qwen3.8-27b").model == "qwen/qwen3.8-27b"


# --------------------------------------------------------------------------
# Live calls: one per provider, off by default
# --------------------------------------------------------------------------

LIVE_SYSTEM = (
    "You read interview experience posts and return JSON matching the schema. "
    "Use null for anything the post does not say. Never invent a detail."
)

LIVE_POST = (
    "Infosys System Engineer interview experience 2023. Round 1 was an online "
    "aptitude test. Round 2 was a technical interview on DBMS and OOPS, where I "
    "was asked to explain normalization and the difference between an abstract "
    "class and an interface. The CTC offered was 3.6 LPA. I was selected."
)

live = pytest.mark.skipif(
    os.environ.get("RUN_LIVE") != "1",
    reason="live provider call; set RUN_LIVE=1 (and the provider's API key) to run it",
)


@live
@pytest.mark.parametrize("provider", PROVIDERS)
def test_live_extraction(provider: str) -> None:
    """One real call per provider, to prove the wiring against the real API.

    Asserts only what the post plainly states, so a stronger or weaker model
    does not make this flaky: the point is that a request succeeds, comes back
    as JSON and passes `ExtractionResult`, not that a particular model reads
    the post a particular way.

    Skipped per provider when that provider's key is unset: having a key for
    one of the two is the normal case (a free tier is per account, and the
    whole reason there are two providers is that you fall back to the other
    when one runs out), so `RUN_LIVE=1` should exercise whatever is
    configured rather than fail over the provider you are not using.
    """
    if not os.environ.get(API_KEY_VARIABLES[provider], "").strip():
        pytest.skip(f"{API_KEY_VARIABLES[provider]} is not set")

    client = get_client(provider)
    result = client.complete_json(LIVE_SYSTEM, LIVE_POST, ExtractionResult)

    extraction = ExtractionResult.model_validate(result)
    assert extraction.is_interview_experience is True
    assert extraction.company is not None and "nfosys" in extraction.company
    assert extraction.rounds, "the post describes two rounds"
