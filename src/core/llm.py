"""OpenRouter model factory. Worker agents use the fast/cheap free model; the
Master QA agent uses the stronger free model. OpenRouter is OpenAI-compatible,
so we use LangChain's ChatOpenAI pointed at OpenRouter's base URL.

Free-tier models are frequently rate-limited upstream (HTTP 429). We wrap the
model in a retrying Runnable so transient throttling recovers automatically
instead of failing the whole pipeline. Wrapping at the Runnable level survives
any .bind()/.with_config() the framework applies to the model.
"""
from __future__ import annotations

import time

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from core.config import settings


def _is_rate_limit(err: Exception) -> bool:
    """True if the exception is an OpenAI/upstream 429 rate-limit error."""
    return (
        type(err).__name__ == "RateLimitError"
        and getattr(type(err), "__module__", "").startswith("openai")
    )


class _RetryingModel(Runnable):
    """Wraps a chat model and retries on transient 429 rate-limit errors."""

    def __init__(self, model: BaseChatModel, max_attempts: int = 4, base_delay: float = 4.0) -> None:
        self._model = model
        self._max_attempts = max_attempts
        self._base_delay = base_delay

    def invoke(self, input, config=None, **kwargs):  # type: ignore[override]
        delay = self._base_delay
        last_err: Exception | None = None
        for attempt in range(self._max_attempts):
            try:
                return self._model.invoke(input, config=config, **kwargs)
            except Exception as err:  # noqa: BLE001 - inspect type to decide retry
                last_err = err
                if _is_rate_limit(err) and attempt < self._max_attempts - 1:
                    import sys as _sys
                    print(f"[retry {attempt+1}] 429 rate-limit, sleeping {delay}s", file=_sys.stderr, flush=True)
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        if last_err is not None:
            raise last_err
        raise RuntimeError("retry loop exited without result")


def get_model(role: str = "worker") -> BaseChatModel:
    """role='worker' -> WORKER_MODEL; role='orchestrator' -> ORCHESTRATOR_MODEL.

    Returns a retrying wrapper around the ChatOpenAI client so transient 429
    rate limits on the free tier are retried with exponential backoff.
    """
    model_name = settings.worker_model if role == "worker" else settings.orchestrator_model
    base = ChatOpenAI(
        model=model_name,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=0.2,
        max_retries=0,  # disable SDK-internal retries; we handle 429 ourselves
    )
    return _RetryingModel(base)
