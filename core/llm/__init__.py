"""LLM providers behind one interface, so Gemini/Groq can be swapped without touching callers.

`get_client("gemini")` or `get_client("groq")` is the only way the rest of the
project should obtain a model, because it is the one place that knows which
environment variable holds which key. A pipeline step therefore takes a
`--provider` flag and nothing else: no imports to change, no key names
spelled out twice.

The provider modules are imported lazily, inside `get_client`, for a reason
that shows up the first time someone installs this project to run the
backend. Importing `core.llm` at module scope would pull in both SDKs - and
`google-genai` alone drags in `google-auth`, `httpx2`, `requests`,
`websockets` and `tenacity`. Deferring the import means a process that only
ever asks for Groq need not have Gemini's dependency tree working, and an
`ImportError` names the provider that is actually missing.

Nothing here reads `.env`. Loading a file is the entry point's decision (a
CLI step or the FastAPI app does it with `python-dotenv`); an import that
quietly rewrote `os.environ` would make the behaviour of a library depend on
the current working directory, which is exactly the surprise CLAUDE.md's
"read keys from environment variables only" is meant to avoid.
"""

from __future__ import annotations

import logging
import os
from typing import Final

from core.llm.base import (
    LLMClient,
    LLMConfigError,
    LLMError,
    LLMResponseError,
    LLMTransportError,
    RateLimiter,
)

logger = logging.getLogger(__name__)

#: Provider name -> the environment variable holding its key. Also the set of
#: names `get_client` accepts, so an unknown provider fails with a list of the
#: real ones instead of a `KeyError`.
API_KEY_VARIABLES: Final[dict[str, str]] = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
}

PROVIDERS: Final[tuple[str, ...]] = tuple(API_KEY_VARIABLES)

__all__ = [
    "API_KEY_VARIABLES",
    "LLMClient",
    "LLMConfigError",
    "LLMError",
    "LLMResponseError",
    "LLMTransportError",
    "PROVIDERS",
    "RateLimiter",
    "get_client",
]


def _api_key(provider: str) -> str:
    """Return the key for `provider`, or explain which variable is unset.

    Keys are never arguments to `get_client`: a key passed as a parameter ends
    up in a CLI history, a log line or a stack frame, and the only place this
    project reads one from is the environment (CLAUDE.md rule 2).
    """
    variable = API_KEY_VARIABLES[provider]
    key = os.environ.get(variable, "").strip()
    if not key:
        raise LLMConfigError(
            f"{variable} is not set, so the {provider} provider cannot be used. "
            f"Copy .env.example to .env and fill it in."
        )
    return key


def get_client(provider: str, *, model: str | None = None) -> LLMClient:
    """Build the client for `provider`, reading its API key from the environment.

    `model` overrides `GEMINI_MODEL` / `GROQ_MODEL` for one client, which is
    what the evaluation step needs when it compares two models on the same
    posts within a single run.

    Raises `LLMConfigError` for an unknown provider or a missing key - before
    any request is attempted, so a misconfigured batch stops at the first post
    rather than logging the same failure a thousand times.
    """
    name = provider.strip().lower()
    if name not in API_KEY_VARIABLES:
        raise LLMConfigError(
            f"unknown LLM provider {provider!r}; expected one of "
            f"{', '.join(PROVIDERS)}"
        )
    api_key = _api_key(name)
    # Imported here, not at module scope: see the module docstring.
    if name == "gemini":
        from core.llm.gemini import GeminiClient

        client: LLMClient = GeminiClient(api_key=api_key, model=model)
    else:
        from core.llm.groq import GroqClient

        client = GroqClient(api_key=api_key, model=model)
    # The model id is worth a log line - the extraction report has to be able
    # to say which model produced a row - and is not sensitive. The key is
    # never logged, here or anywhere else.
    logger.info("using the %s provider with model %s", client.provider, client.model)
    return client
