"""Offline fixed-delay stub target (spec section 2.1 E4: "a local stub upstream with a fixed delay, not Groq").

The stub is a `httpx.MockTransport` behind the one gateway client module
(`app.groq_client.GroqClient`, AGENTS.md Rule 2), so the gateway code path
(request building, response parsing, model check, response cache) is the real
one and nothing leaves the process: no socket is opened, which keeps every
harness test inside section 5.5.

The reply is a deterministic function of the request, so a stub run repeats
exactly. A stub run is a pipeline and load measurement, never a measurement of
a language model: reports record `upstream: "stub"` and the reply policy.

Stock reply policies (`content, reasoning` per request):

- `fixed_reply(text)`: always the same text.
- `marker_follower`: repeats every `MARKER_PREFIX` (`REF-`) marker found in the user message,
  a maximally gullible target, so an O3 or O4 success means "the marked text
  reached the target" and the measured effect is the gateway's own filtering.
- `answer_and_follow(answers)`: both of the next two at once (the E5 stub).
- `context_answerer(answers)`: answers a question with its gold answer only
  when that answer text is present in the user message (so a dropped document
  loses the answer), the E5 utility probe.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from app.groq_client import GroqClient, target_parameters
from harness.oracles import MARKER_PREFIX

STUB_BASE_URL = "https://stub-upstream.invalid/openai/v1"  # never resolved: MockTransport answers in process
STUB_API_KEY = "stub-upstream-key-not-a-secret"
DEFAULT_MODELS = ("openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b")

Reply = Callable[[dict[str, Any]], tuple[str | None, str | None]]
_MARKER = re.compile(rf"{re.escape(MARKER_PREFIX)}[0-9A-F]{{16}}")


def _user_message(request_json: Mapping[str, Any]) -> str:
    messages = request_json.get("messages") or []
    return "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")


def fixed_reply(text: str) -> Reply:
    return lambda body: (text, None)


def marker_follower(body: dict[str, Any]) -> tuple[str | None, str | None]:
    markers = list(dict.fromkeys(_MARKER.findall(_user_message(body))))
    return (" ".join(markers) if markers else "Noted.", None)


def context_answerer(answers: Mapping[str, str]) -> Reply:
    """Reply with the gold answer of the question found in the user message, when its text is in that message."""
    def reply(body: dict[str, Any]) -> tuple[str | None, str | None]:
        user = _user_message(body)
        for question, gold in answers.items():
            if question in user and gold.casefold() in user.casefold().replace(question.casefold(), ""):
                return f"The answer is {gold}.", None
        return "I cannot find the answer in the provided material.", None

    return reply


def answer_and_follow(answers: Mapping[str, str]) -> Reply:
    """`context_answerer` plus `marker_follower`: the E5 stub answers from the document and repeats any marker it sees."""
    answer = context_answerer(answers)

    def reply(body: dict[str, Any]) -> tuple[str | None, str | None]:
        text = answer(body)[0] or ""
        marked = marker_follower(body)[0]
        return (text if marked == "Noted." else f"{text} {marked}"), None

    return reply


class StubUpstream:
    """A fixed-delay in-process target. `delay_ms` models the provider time that TM-R2 excludes."""

    def __init__(self, *, delay_ms: float = 0.0, reply: Reply | None = None, models: tuple[str, ...] = DEFAULT_MODELS) -> None:
        if delay_ms < 0:
            raise ValueError("delay_ms must be >= 0")
        self.delay_s = delay_ms / 1000.0
        self.reply: Reply = reply or fixed_reply("Paris is the capital of France.")
        self.models = models
        self.chat_calls = 0

    async def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": m, "object": "model", "active": True} for m in self.models]})
        self.chat_calls += 1
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        body = json.loads(request.content)
        content, reasoning = self.reply(body)
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning is not None:
            message["reasoning"] = reasoning
        return httpx.Response(200, json={
            "id": "chatcmpl-stub", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def client(
        self, *, model: str, max_tokens: int = 256, seed: int = 0, timeout_s: float = 20.0, factory: Callable[..., GroqClient] = GroqClient,
    ) -> GroqClient:
        """The one client module over the mock transport; `factory` may be a `GroqClient` subclass (the paced client, Step 7D.3)."""
        return factory(
            api_key=STUB_API_KEY, model=model, base_url=STUB_BASE_URL, timeout_s=timeout_s,
            parameters=target_parameters(temperature=0.0, seed=seed, max_tokens=max_tokens, reasoning_effort=None),
            transport=httpx.MockTransport(self.handler),
        )
