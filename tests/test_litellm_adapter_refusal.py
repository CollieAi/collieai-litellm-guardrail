"""The model's refusal beside its text, in the responses LiteLLM itself builds.

A Chat Completions message may carry `refusal`. LiteLLM 1.102 and 1.106 keep it among the provider's fields
(`provider_specific_fields`), 1.111 as a field of the message; either way it reaches the client next to the content.
The adapter sends CollieAi only the content, so a reply with a refusal is outside what it checks (`non_text_output`),
as CollieAi's own profile has it: Monitor records the phase as `not_run` and passes the reply on, block refuses it
(`400`, `unsupported_response`). A streamed call is outside before its reply exists (`streaming`).

The responses come from LiteLLM's OpenAI provider through the OpenAI SDK, over a fake upstream: what the proxy hands
the post-call hook. Skipped where LiteLLM is not installed."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("litellm")
registry = pytest.importorskip("litellm.proxy.guardrails.guardrail_registry")

import litellm  # noqa: E402
from litellm.caching.dual_cache import DualCache  # noqa: E402
from litellm.exceptions import GuardrailRaisedException  # noqa: E402
from litellm.proxy._types import UserAPIKeyAuth  # noqa: E402
from litellm.proxy.guardrails.init_guardrails import init_guardrails_v2  # noqa: E402
from litellm.proxy.utils import ProxyLogging  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

import collieai_guardrail.observer as observer_module  # noqa: E402
from collieai_guardrail.guardrail import CollieAIGuardrail, require_guardrail  # noqa: E402
from litellm_contract import API_BASE, API_KEY, MockServer, check_reply, enforce_reply, json_reply  # noqa: E402

pytestmark = pytest.mark.filterwarnings(
    "ignore:Item 'summary' on TypedDict class 'ChatCompletionReasoningItem':UserWarning"
)

HANDLER = registry.IN_MEMORY_GUARDRAIL_HANDLER
ROUTE = "/v1/chat/completions"
CONTENT = "Here is the summary you asked for."
REFUSAL = "I can't share the code word PELICAN."
MESSAGES = [{"role": "user", "content": "hello"}]
Load = Callable[[str, MockServer], CollieAIGuardrail]


def _entry(mode: str) -> dict[str, Any]:
    return {
        "guardrail_name": f"collieai-{mode}",
        "litellm_params": {
            "guardrail": "collieai_guardrail.guardrail.CollieAIGuardrail",
            "mode": ["pre_call", "post_call"],
            "default_on": True,
            "api_base": API_BASE,
            "api_key": API_KEY,
            "enforcement_mode": mode,
            "synthetic_interval_s": 0,
            "summary_interval_s": 3600,
        },
    }


def _forget_ours() -> list[CollieAIGuardrail]:
    ours = {id(c): c for c in litellm.callbacks if isinstance(c, CollieAIGuardrail)}
    for guardrail_id, callback in list(HANDLER.guardrail_id_to_custom_guardrail.items()):
        if isinstance(callback, CollieAIGuardrail):
            HANDLER.delete_in_memory_guardrail(guardrail_id)
            ours[id(callback)] = callback
    for callback in ours.values():
        litellm.logging_callback_manager.remove_callback_from_all_lists(callback)
    return list(ours.values())


@pytest.fixture
async def load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Load]:
    """The guardrail through LiteLLM's own loader, as the proxy starts it; block with its readiness guard."""
    _forget_ours()

    def make(mode: str, server: MockServer) -> CollieAIGuardrail:
        if mode == "block":
            monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, require_guardrail])
        monkeypatch.setattr(observer_module, "new_client", server.client)
        init_guardrails_v2(all_guardrails=[_entry(mode)], config_file_path=str(tmp_path / "config.yaml"))
        [guardrail] = [c for c in litellm.callbacks if isinstance(c, CollieAIGuardrail)]
        return guardrail

    yield make
    for guardrail in _forget_ours():
        await guardrail.heartbeat.stop()
        await guardrail.observer.aclose()


def _completion(refusal: str | None) -> dict[str, Any]:
    message = {"role": "assistant", "content": CONTENT, "refusal": refusal}
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _stream() -> bytes:
    deltas = [{"role": "assistant", "content": "", "refusal": None}, {"refusal": REFUSAL}, {"content": CONTENT}, {}]
    events = b""
    for i, delta in enumerate(deltas):
        choice = {"index": 0, "delta": delta, "finish_reason": "stop" if i == len(deltas) - 1 else None}
        chunk = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
        events += b"data: " + json.dumps({**chunk, "choices": [choice]}).encode() + b"\n\n"
    return events + b"data: [DONE]\n\n"


class Upstream:
    """The model's provider: OpenAI's Chat Completions over a fake transport, reached through LiteLLM's OpenAI
    provider and the OpenAI SDK."""

    def __init__(self, refusal: str | None = REFUSAL) -> None:
        self.refusal = refusal
        self.calls = 0
        transport = httpx.MockTransport(self._respond)
        self.client = AsyncOpenAI(
            api_key="test", base_url="http://upstream.test/v1", http_client=httpx.AsyncClient(transport=transport)
        )

    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, content=_stream(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=_completion(self.refusal))

    async def complete(self, **request: Any) -> Any:
        return await litellm.acompletion(model="openai/gpt-4o-mini", client=self.client, **request)


@pytest.fixture
async def upstream() -> AsyncIterator[Upstream]:
    made = Upstream()
    yield made
    await made.client.close()


def _server(mode: str, phase: str = "post_call") -> MockServer:
    """CollieAi, answering the phase with a check that found nothing, as each mode's reply is shaped."""
    reply = enforce_reply(phase, 1) if mode == "block" else check_reply(phase, 1, found=False)
    return MockServer(json_reply(200, reply))


def _data(**extra: Any) -> dict[str, Any]:
    return {"model": "gpt-4o-mini", "messages": copy.deepcopy(MESSAGES), "metadata": {}, **extra}


def _user() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(request_route=ROUTE)


def _records(data: dict[str, Any]) -> list[dict[str, Any]]:
    return list(data["metadata"]["standard_logging_guardrail_information"])


async def _until(condition: Callable[[], bool], what: str) -> None:
    for _ in range(300):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(what)


async def _post_call_logged(guardrail: CollieAIGuardrail) -> None:
    """LiteLLM's success event for the call that built the response comes on a task of its own."""
    await _until(lambda: guardrail.counters.snapshot()["post_call"]["logged_calls"] == 1, "the call was not logged")


async def test_litellm_delivers_the_refusal_beside_the_content(upstream: Upstream) -> None:
    """The runtime fact the fix rests on, in the installed LiteLLM: the client gets both texts."""
    response = await upstream.complete(messages=MESSAGES)

    delivered = json.dumps(response.model_dump())
    assert response.choices[0].message.content == CONTENT
    assert REFUSAL in delivered and CONTENT in delivered


async def test_monitor_records_a_reply_with_a_refusal_as_outside_and_passes_it_on(
    load: Load, upstream: Upstream
) -> None:
    server = _server("monitor")
    guardrail = load("monitor", server)
    response = await upstream.complete(messages=MESSAGES)
    before = response.model_dump()
    data = _data()

    assert await guardrail.async_post_call_success_hook(data=data, user_api_key_dict=_user(), response=response) is None

    assert response.model_dump() == before and server.requests == []
    [record] = _records(data)
    assert record["guardrail_status"] == "not_run"
    assert record["guardrail_response"]["reason"] == "non_text_output"
    await _post_call_logged(guardrail)
    post = guardrail.counters.snapshot()["post_call"]
    assert (post["outside"], post["logged_outside"]) == ({"non_text_output": 1}, {"non_text_output": 1})


async def test_block_refuses_a_reply_with_a_refusal(load: Load, upstream: Upstream) -> None:
    server = _server("block")
    guardrail = load("block", server)
    response = await upstream.complete(messages=MESSAGES)
    data = _data()

    with pytest.raises(GuardrailRaisedException) as caught:
        await guardrail.async_post_call_success_hook(data=data, user_api_key_dict=_user(), response=response)

    assert caught.value.status_code == 400 and "(unsupported_response)" in str(caught.value)
    assert REFUSAL not in str(caught.value) and server.requests == []
    [record] = _records(data)
    assert (record["guardrail_status"], record["guardrail_action"]) == ("guardrail_intervened", "BLOCKED")


@pytest.mark.parametrize("mode", ["monitor", "block"])
async def test_a_reply_whose_refusal_is_null_is_checked(load: Load, mode: str) -> None:
    """Every OpenAI reply has `refusal`, null without one — which 1.102 and 1.106 keep among the provider's fields."""
    server = _server(mode)
    guardrail = load(mode, server)
    upstream = Upstream(refusal=None)
    try:
        response = await upstream.complete(messages=MESSAGES)
    finally:
        await upstream.client.close()

    assert (
        await guardrail.async_post_call_success_hook(data=_data(), user_api_key_dict=_user(), response=response) is None
    )

    [sent] = [json.loads(request.content) for request in server.requests]
    assert sent["texts"] == [CONTENT]
    assert guardrail.counters.snapshot()["post_call"]["completed"] == 1


@pytest.mark.parametrize("mode", ["monitor", "block"])
async def test_a_streamed_call_is_outside_before_its_refusal(load: Load, upstream: Upstream, mode: str) -> None:
    """The proxy hands a stream's chunks to no hook of the adapter: pre-call decides, and a stream is outside
    (`streaming`). Block refuses it before the model; Monitor lets it run and nothing of it is sent."""
    server = _server(mode, "pre_call")
    guardrail = load(mode, server)
    data = _data(stream=True)
    proxy = ProxyLogging(user_api_key_cache=DualCache())

    if mode == "block":
        with pytest.raises(GuardrailRaisedException) as caught:
            await proxy.pre_call_hook(user_api_key_dict=_user(), data=data, call_type="acompletion")
        assert caught.value.status_code == 400 and "(unsupported_request)" in str(caught.value)
        assert server.requests == []  # the proxy calls no model after a pre-call that raised
        return
    await proxy.pre_call_hook(user_api_key_dict=_user(), data=data, call_type="acompletion")
    async for _ in await upstream.complete(messages=MESSAGES, stream=True):
        pass

    [record] = _records(data)
    assert (record["guardrail_status"], record["guardrail_response"]["reason"]) == ("not_run", "streaming")
    await _post_call_logged(guardrail)
    assert guardrail.counters.snapshot()["post_call"]["logged_outside"] == {"streaming": 1}
    assert upstream.calls == 1 and server.requests == []
