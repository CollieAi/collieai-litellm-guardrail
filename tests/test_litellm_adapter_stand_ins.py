"""Stand-ins in block mode, the adapter's core: what it says to the server, how it reads the stand-ins the server
answers, and how it puts them in the request and the restored text in the response. No LiteLLM needed; the glue's
part is in `test_litellm_adapter_enforce.py`."""

from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest

from collieai_guardrail.config import AdapterConfig
from collieai_guardrail.observer import Observer, Outcome
from collieai_guardrail.payload import CallFacts, Sender, post_call_payload, pre_call_payload
from collieai_guardrail.stand_ins import (
    STATE_KEY,
    json_response,
    kept_state,
    restore_response,
    text_slots,
    with_stand_ins,
)
from collieai_guardrail.verdict import Check, Rejected, parse_check
from litellm_contract import (
    API_BASE,
    API_KEY,
    MockServer,
    chat_request,
    chat_response,
    check_reply,
    enforce_reply,
    json_reply,
)

FACTS = CallFacts(operation_id="0123456789abcdef0123456789abcdef")
STATE = "v1.c2VhbGVk"
TEXTS = ["You are helpful.", "my card is 4000 0000 0000 0002 and the code word is [TERM_K7Q2]", "and one more part"]


def stand_in_reply(phase: str = "pre_call", texts: list[str] | None = None, **stand_ins: Any) -> dict[str, Any]:
    """The route's answer with stand-ins: pre-call every text in stand-in form and the sealed table, post-call the
    reply restored."""
    texts = list(TEXTS if texts is None and phase == "pre_call" else texts or ["restored reply"])
    reply = enforce_reply(phase, len(texts) if phase == "pre_call" else 1)
    reply["texts"] = texts
    defaults: dict[str, Any] = (
        {"replaced": 2, "state": STATE} if phase == "pre_call" else {"restored": 1, "withheld": 0}
    )
    reply["collieai"]["stand_ins"] = {**defaults, **stand_ins}
    return reply


def _parse(reply: dict[str, Any], phase: str = "pre_call", **kwargs: Any) -> Check | Rejected:
    kwargs.setdefault("enforce", True)
    kwargs.setdefault("stand_ins", True)
    return parse_check(json.dumps(reply).encode(), phase=phase, **kwargs)


# ------------------------------------------------------------------ the reply


class TestTheReply:
    def test_pre_call_texts_and_the_table_are_read_apart_from_the_diagnostics(self) -> None:
        check = _parse(stand_in_reply())

        assert isinstance(check, Check) and check.stand_ins is not None
        assert (check.stand_ins.texts, check.stand_ins.state, check.stand_ins.replaced) == (tuple(TEXTS), STATE, 2)
        assert check.diagnostics["stand_ins"] == {"replaced": 2}
        assert STATE not in json.dumps(check.diagnostics) and "TERM_K7Q2" not in json.dumps(check.diagnostics)
        assert STATE not in repr(check)

    def test_post_call_reads_the_restored_text(self) -> None:
        check = _parse(stand_in_reply("post_call", withheld=1), "post_call")

        assert isinstance(check, Check) and check.stand_ins is not None
        assert (check.stand_ins.texts, check.stand_ins.restored, check.stand_ins.withheld) == (
            ("restored reply",),
            1,
            1,
        )
        assert check.diagnostics["stand_ins"] == {"restored": 1, "withheld": 1}

    @pytest.mark.parametrize("phase", ["pre_call", "post_call"])
    def test_the_acknowledgement_alone_is_a_check_with_nothing_to_apply(self, phase: str) -> None:
        """The server answers the adapter's word even where no stand-in rule acted."""
        check = _parse(enforce_reply(phase, 1), phase)

        assert isinstance(check, Check) and check.stand_ins is None
        assert "stand_ins" not in check.diagnostics

    @pytest.mark.parametrize("stand_ins", [True, False], ids=["declared", "not declared"])
    @pytest.mark.parametrize("phase", ["pre_call", "post_call"])
    def test_a_none_without_the_acknowledgement_is_no_check(self, phase: str, stand_ins: bool) -> None:
        """What a server that does not know the word answers — before 2026.11.30 for a stand-in rule's call,
        before 2026.12.08.1 for any other: the adapter cannot tell the two apart, so neither is a check. Also where
        the adapter cannot apply stand-ins: LiteLLM's options drop what it returns, not its refusal."""
        reply = enforce_reply(phase, 1)
        del reply["collieai"]["stand_ins_read"]

        assert _parse(reply, phase, stand_ins=stand_ins) == Rejected("stand_ins_missing")

    def test_monitor_asks_for_no_acknowledgement(self) -> None:
        reply = enforce_reply("pre_call", 1)
        del reply["collieai"]["stand_ins_read"]
        reply["collieai"]["mode"] = "monitor"

        assert isinstance(_parse(reply, enforce=False, stand_ins=False), Check)

    @pytest.mark.parametrize("phase", ["pre_call", "post_call"])
    def test_stand_ins_without_the_acknowledgement_are_no_check(self, phase: str) -> None:
        """A server between 2026.11.30 and 2026.12.08.1 answers stand-ins without the acknowledgement, and
        lacks the later checks — a value split across a message's parts would go to the model whole."""
        reply = stand_in_reply(phase)
        del reply["collieai"]["stand_ins_read"]

        assert _parse(reply, phase) == Rejected("stand_ins_missing")

    @pytest.mark.parametrize("acknowledgement", [False, 1, "true", {}, None], ids=repr)
    def test_an_acknowledgement_other_than_true_is_no_check(self, acknowledgement: Any) -> None:
        reply = enforce_reply("pre_call", 1)
        reply["collieai"]["stand_ins_read"] = acknowledgement

        assert _parse(reply) == Rejected("stand_ins_missing")

    @pytest.mark.parametrize(
        ("phase", "counts"),
        [
            ("pre_call", {"replaced": 0}),
            ("pre_call", {"replaced": 0, "restored": 1}),
            ("pre_call", {"replaced": 0, "state": STATE}),
            ("post_call", {"restored": 0, "withheld": 0}),
            ("post_call", {"restored": 0, "withheld": 0, "replaced": 1}),
            ("pre_call", None),
        ],
        ids=["zero", "the other phase's count", "a table", "zeros", "the other phase's count", "null"],
    )
    def test_counts_without_texts_are_no_check(self, phase: str, counts: Any) -> None:
        """`collieai.stand_ins` comes only with `texts`, as 1.1.0 and 1.1.1 read it: the acknowledgement carries no
        count to contradict."""
        reply = enforce_reply(phase, 1)
        reply["collieai"]["stand_ins"] = counts

        assert _parse(reply, phase) == Rejected("stand_ins")

    @pytest.mark.parametrize("stand_ins", [True, False], ids=["declared", "not declared"])
    @pytest.mark.parametrize("phase", ["pre_call", "post_call"])
    def test_a_block_needs_no_acknowledgement(self, phase: str, stand_ins: bool) -> None:
        """Only a `NONE` lets values through, so only a `NONE` must acknowledge. A server
        before 2026.12.08.1 still blocks what its policy blocks (`400`), as the docs tell an operator testing the
        upgrade."""
        reply = enforce_reply(phase, 1, blocked=True)
        assert "stand_ins_read" not in reply["collieai"]

        check = _parse(reply, phase, stand_ins=stand_ins)

        assert isinstance(check, Check) and check.blocked

    @pytest.mark.parametrize(
        "change",
        [
            lambda r: r.pop("texts"),
            lambda r: r["collieai"].pop("stand_ins"),
            lambda r: r.update(texts=TEXTS[:2]),
            lambda r: r.update(texts=[*TEXTS[:2], 3]),
            lambda r: r.update(texts="one string"),
            lambda r: r["collieai"]["stand_ins"].update(state="v2.abc"),
            lambda r: r["collieai"]["stand_ins"].update(state=None),
            lambda r: r["collieai"]["stand_ins"].update(replaced=-1),
            lambda r: r["collieai"]["stand_ins"].update(replaced=True),
            lambda r: r["collieai"].update(stand_ins=[1]),
        ],
        ids=[
            "no texts",
            "no stand_ins",
            "a text short",
            "a text not a string",
            "texts not a list",
            "another state version",
            "no state",
            "a negative count",
            "a bool count",
            "stand_ins not an object",
        ],
    )
    def test_pre_call_out_of_its_shape_is_no_check(self, change: Any) -> None:
        reply = stand_in_reply()
        change(reply)

        assert isinstance(_parse(reply), Rejected)

    @pytest.mark.parametrize(
        "change",
        [
            lambda r: r.update(texts=["a", "b"]),
            lambda r: r["collieai"]["stand_ins"].pop("withheld"),
            lambda r: r["collieai"]["stand_ins"].update(restored="1"),
        ],
        ids=["two texts", "no withheld", "a string count"],
    )
    def test_post_call_out_of_its_shape_is_no_check(self, change: Any) -> None:
        reply = stand_in_reply("post_call")
        change(reply)

        assert isinstance(_parse(reply, "post_call"), Rejected)

    def test_texts_to_an_adapter_that_does_not_apply_them_are_no_check(self) -> None:
        assert _parse(stand_in_reply(), stand_ins=False) == Rejected("replacement_key")
        only_counts = enforce_reply()
        only_counts["collieai"]["stand_ins"] = {"replaced": 0, "state": STATE}
        assert _parse(only_counts, stand_ins=False) == Rejected("stand_ins")

    def test_monitor_never_takes_texts(self) -> None:
        reply = stand_in_reply()
        reply["collieai"]["mode"] = "monitor"

        assert _parse(reply, enforce=False) == Rejected("replacement_key")

    def test_a_block_with_texts_is_no_check(self) -> None:
        reply = enforce_reply(blocked=True)
        reply["texts"] = TEXTS

        assert _parse(reply) == Rejected("replacement_key")


# ------------------------------------------------------------------ what the adapter sends


class TestTheRequest:
    def _sender(self, **kwargs: Any) -> Sender:
        return Sender(adapter_version="1.1.0", litellm_version="1.102.4", budget_ms=2000, **kwargs)

    def test_block_says_it_applies_stand_ins(self) -> None:
        payload = pre_call_payload(chat_request(), FACTS, self._sender(enforcement="block", stand_ins=True))

        assert payload["additional_provider_specific_params"]["collieai"]["stand_ins"] is True  # type: ignore[index]

    def test_monitor_never_does(self) -> None:
        payload = pre_call_payload(chat_request(), FACTS, self._sender(stand_ins=True))

        assert "stand_ins" not in payload["additional_provider_specific_params"]["collieai"]  # type: ignore[operator]

    def test_post_call_brings_back_the_table_and_the_json_flag(self) -> None:
        sender = self._sender(enforcement="block", stand_ins=True)
        payload = post_call_payload(chat_request(), "reply", FACTS, sender, stand_in_state=STATE, json_response=True)

        collieai = payload["additional_provider_specific_params"]["collieai"]  # type: ignore[index]
        assert (collieai["stand_in_state"], collieai["json_response"]) == (STATE, True)

    def test_without_a_table_post_call_says_nothing_of_it(self) -> None:
        sender = self._sender(enforcement="block", stand_ins=True)
        payload = post_call_payload(chat_request(), "reply", FACTS, sender, json_response=True)

        collieai = payload["additional_provider_specific_params"]["collieai"]  # type: ignore[index]
        assert "stand_in_state" not in collieai and "json_response" not in collieai

    def test_the_json_flag_follows_the_requests_response_format(self) -> None:
        assert json_response(chat_request(response_format={"type": "json_object"}))
        assert json_response(chat_request(response_format=SimpleNamespace(type="json_object")))
        # Structured Outputs reply in JSON too.
        assert json_response(chat_request(response_format={"type": "json_schema", "json_schema": {"name": "x"}}))
        assert not json_response(chat_request(response_format={"type": "text"}))
        assert not json_response(chat_request())


# ------------------------------------------------------------------ applying them


class TestApplying:
    def test_every_text_slot_takes_its_text_and_the_callers_messages_stay(self) -> None:
        request = chat_request()
        before = copy.deepcopy(request["messages"])

        replaced = with_stand_ins(request["messages"], ["s", "u", "p"])

        assert replaced == [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "user", "content": [{"type": "text", "text": "p"}]},
        ]
        assert request["messages"] == before

    def test_texts_that_do_not_fit_are_not_applied(self) -> None:
        messages = chat_request()["messages"]

        assert text_slots(messages) == 3
        assert with_stand_ins(messages, ["s", "u"]) is None
        assert with_stand_ins(messages, ["s", "u", "p", "q"]) is None
        assert with_stand_ins([{"role": "user", "content": None}], []) is None

    def test_the_restored_text_goes_into_the_one_choice(self) -> None:
        response = chat_response()
        assert restore_response(response, "back") and response["choices"][0]["message"]["content"] == "back"

        message = SimpleNamespace(content="stand-in")
        assert restore_response(SimpleNamespace(choices=[SimpleNamespace(message=message)]), "back")
        assert message.content == "back"

    def test_a_choice_whose_text_changed_loses_its_logprobs(self) -> None:
        """They spell out the stand-ins — both shapes."""
        response = chat_response("stand-in")
        response["choices"][0]["logprobs"] = {"content": [{"token": "stand-in", "logprob": -0.1}]}
        assert restore_response(response, "back")
        assert response["choices"][0]["logprobs"] is None

        choice = SimpleNamespace(message=SimpleNamespace(content="stand-in"), logprobs={"content": []})
        assert restore_response(SimpleNamespace(choices=[choice]), "back")
        assert (choice.message.content, choice.logprobs) == ("back", None)

    def test_an_unchanged_text_keeps_its_logprobs(self) -> None:
        response = chat_response("same")
        response["choices"][0]["logprobs"] = {"content": []}
        assert restore_response(response, "same")
        assert response["choices"][0]["logprobs"] == {"content": []}

    def test_a_response_without_its_one_choice_takes_nothing(self) -> None:
        assert not restore_response({"choices": []}, "back")
        assert not restore_response({"choices": [{"message": {}}, {"message": {}}]}, "back")
        assert not restore_response({"choices": [{}]}, "back")

    def test_only_a_table_of_its_form_is_kept(self) -> None:
        assert kept_state({STATE_KEY: STATE}) == STATE
        assert kept_state({STATE_KEY: "not a table"}) is None
        assert kept_state({STATE_KEY: 7}) is None
        assert kept_state(None) is None


# ------------------------------------------------------------------ the observer


def _observer(server: MockServer, *, mode: str = "block", stand_ins: bool = True) -> Observer:
    config = AdapterConfig(api_base=API_BASE, api_key=API_KEY, enforcement_mode=mode)
    return Observer(config, litellm_version="1.102.4", client=server.client(), stand_ins=lambda: stand_ins)


class TestTheObserver:
    async def test_a_pre_call_with_stand_ins_is_intervened_and_goes_on(self) -> None:
        server = MockServer(json_reply(200, stand_in_reply()))
        outcome = await asyncio.wait_for(
            _observer(server).observe_request(chat_request(), call_type="acompletion", facts=FACTS), 5
        )

        assert outcome.result == "completed" and outcome.refusal is None
        assert outcome.check is not None and outcome.check.stand_ins is not None
        assert outcome.guardrail_status == "guardrail_intervened"
        assert outcome.diagnostics()["effective"] == "stand_ins"
        assert server.bodies[0]["additional_provider_specific_params"]["collieai"]["stand_ins"] is True

    async def test_none_replaced_is_no_intervention(self) -> None:
        server = MockServer(json_reply(200, stand_in_reply(replaced=0)))
        outcome = await _observer(server).observe_request(chat_request(), call_type="acompletion", facts=FACTS)

        assert outcome.guardrail_status == "success"

    async def test_post_call_sends_the_table_back(self) -> None:
        server = MockServer(json_reply(200, stand_in_reply("post_call")))
        request = chat_request(response_format={"type": "json_object"})
        outcome: Outcome = await _observer(server).observe_response(
            request, chat_response(), call_type="acompletion", facts=FACTS, stand_in_state=STATE
        )

        collieai = server.bodies[0]["additional_provider_specific_params"]["collieai"]
        assert (collieai["stand_in_state"], collieai["json_response"]) == (STATE, True)
        assert outcome.check is not None and outcome.check.stand_ins is not None

    async def test_an_observer_that_cannot_apply_them_does_not_say_it_can(self) -> None:
        server = MockServer(json_reply(200, enforce_reply()))
        await _observer(server, stand_ins=False).observe_request(chat_request(), call_type="acompletion", facts=FACTS)

        assert "stand_ins" not in server.bodies[0]["additional_provider_specific_params"]["collieai"]

    async def test_a_post_call_that_can_no_longer_restore_its_table_refuses(self) -> None:
        """Pre-call applied stand-ins and kept the table; LiteLLM then dropped what the guardrail
        returns (an option set between the phases). The reply would reach the caller with the stand-ins in it."""
        server = MockServer(json_reply(200, stand_in_reply("post_call")))
        outcome = await _observer(server, stand_ins=False).observe_response(
            chat_request(), chat_response(), call_type="acompletion", facts=FACTS, stand_in_state=STATE
        )

        assert (outcome.result, outcome.reason, outcome.detail) == ("bypass", "capability", "stand_ins_unsupported")
        assert outcome.refusal == (503, "guardrail_unavailable") and server.bodies == []

    async def test_monitor_checks_the_reply_whatever_table_the_caller_planted(self) -> None:
        """A Monitor guardrail on post-call alone takes the state from the caller's metadata; it
        neither refuses nor skips the check, and sends no state."""
        server = MockServer(json_reply(200, check_reply("post_call", 1, found=False)))
        outcome = await _observer(server, mode="monitor", stand_ins=False).observe_response(
            chat_request(), chat_response(), call_type="acompletion", facts=FACTS, stand_in_state=STATE
        )

        assert outcome.result == "completed" and outcome.refusal is None
        assert "stand_in_state" not in server.bodies[0]["additional_provider_specific_params"]["collieai"]

    async def test_a_post_call_without_a_table_goes_on_when_stand_ins_no_longer_apply(self) -> None:
        server = MockServer(json_reply(200, enforce_reply("post_call", 1)))
        outcome = await _observer(server, stand_ins=False).observe_response(
            chat_request(), chat_response(), call_type="acompletion", facts=FACTS
        )

        assert outcome.result == "completed" and outcome.refusal is None

    async def test_texts_to_an_observer_that_cannot_apply_them_refuse_the_call(self) -> None:
        server = MockServer(json_reply(200, stand_in_reply()))
        outcome = await _observer(server, stand_ins=False).observe_request(
            chat_request(), call_type="acompletion", facts=FACTS
        )

        assert (outcome.result, outcome.reason, outcome.detail) == ("bypass", "protocol", "replacement_key")
        assert outcome.refusal == (503, "guardrail_unavailable")
