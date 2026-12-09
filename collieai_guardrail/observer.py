"""One phase of one call, end to end.

`observe_request` (pre-call) and `observe_response` (post-call) decide eligibility, build and send the one request,
and read the reply under the phase's deadline, which starts when the phase does. They never raise — only a
cancellation of the caller goes on, counted first as the `cancelled` bypass — and never change what they are given:
the outcome is a value the LiteLLM glue records. Every outcome is exactly one of a completed check, a bypass by
reason, or outside the supported profile by reason. Whatever a reply says, it is read by the deadline or it is
`timeout`.

In `block` (enforce with blocking only) an outcome also says whether the call is refused, and how (`refusal`): a
check the server answered `BLOCKED` — 400; a call outside the supported profile, unless its type generates nothing a
policy could block (`UNCHECKED_CALL_TYPES`) — 400; a bypass the request itself causes (`REQUEST_REASONS`) — 400 as
outside, since the same call meets it again; any other bypass — 503, fail-closed. The glue raises it; the observer
still never does.

With stand-ins (block, an adapter that applies them), a completed check may carry the texts to apply
(`Check.stand_ins`): the glue applies them. A pre-call that replaced values is `guardrail_intervened` in LiteLLM's
record — the call went on, changed. Whether the adapter applies them is asked again for every observation
(`stand_ins`): LiteLLM's built-in integration sets the options that drop what a guardrail returns after building it.
In block, a post-call that brings back the table its pre-call kept, where the adapter no longer applies stand-ins, is
refused as the server refuses such a call (`capability`, `stand_ins_unsupported`): the reply could not be restored.

Logs carry the phase, the reason, a detail code, the HTTP status, the rule a refusal names and the guardrail's name —
never a text, a key or an identifier of the user's call. A bypass of a call is logged at WARNING at most once a minute
per phase and reason, with the number held back since; the counters have every one. A synthetic check's
(`count=False`) is not: the heartbeat reports its outcome, and it takes no place of a call's warning.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

import httpx

from collieai_guardrail import __version__
from collieai_guardrail.config import MAX_REPLY_BYTES, AdapterConfig, named
from collieai_guardrail.counters import Counters
from collieai_guardrail.eligibility import (
    UNCHECKED_CALL_TYPES,
    output_outside_reason,
    request_outside_reason,
    response_text,
)
from collieai_guardrail.payload import CallFacts, Sender, encode, post_call_payload, pre_call_payload
from collieai_guardrail.stand_ins import json_response
from collieai_guardrail.transport import Failure, new_client, post_once
from collieai_guardrail.verdict import Check, Rejected, error_detail, error_reason, parse_check

logger = logging.getLogger("collieai_guardrail")

PRE_CALL = "pre_call"
POST_CALL = "post_call"
#: LiteLLM's `GuardrailStatus` for each result. A check that found something is `guardrail_flagged` — LiteLLM's
#: «allowed content through but recorded a non-blocking violation»: Monitor never intervenes, so never
#: `guardrail_intervened`. One that found nothing where a rule did not run gave no full answer:
#: `guardrail_failed_to_respond`, as a bypass. What was found comes first: a partial result that found something is
#: flagged. A bypass is never `success`.
GuardrailStatus = Literal[
    "success", "guardrail_flagged", "guardrail_failed_to_respond", "not_run", "guardrail_intervened"
]
GUARDRAIL_STATUS: dict[str, GuardrailStatus] = {
    "completed": "success",
    "bypass": "guardrail_failed_to_respond",
    "outside": "not_run",
}
FLAGGED_STATUS: GuardrailStatus = "guardrail_flagged"
DEGRADED_STATUS: GuardrailStatus = "guardrail_failed_to_respond"
#: LiteLLM's `guardrail_action` of a completed check: the route's own action, never what Enforce would have done.
GUARDRAIL_ACTION = "NONE"
#: In `block`: a refused call's action, and its status — a block or an unsupported call is an intervention, a check
#: that could not be made a failure to respond; the call is refused either way.
BLOCKED_ACTION = "BLOCKED"
INTERVENED_STATUS: GuardrailStatus = "guardrail_intervened"
#: The code of each refusal, with the status the call is refused with.
BLOCK_CODES = {PRE_CALL: "content_blocked", POST_CALL: "response_blocked"}
UNSUPPORTED_CODES = {PRE_CALL: "unsupported_request", POST_CALL: "unsupported_response"}
UNAVAILABLE_CODE = "guardrail_unavailable"
#: Bypass reasons of the request itself — over the profile's limits, or a text shape it does not take: the same call
#: meets them again, so block refuses it as outside what the adapter checks, not as a check that may be retried.
REQUEST_REASONS = frozenset({"limit", "shape"})
#: The server's code for a stand-in policy's call an adapter cannot apply stand-ins to; the adapter's own refusal of a
#: post-call that could not restore its reply says it too.
STAND_INS_UNSUPPORTED = "stand_ins_unsupported"
WARNING_INTERVAL_S = 60.0


@dataclass(frozen=True)
class Outcome:
    phase: str
    result: str  # completed | bypass | outside
    reason: str | None = None
    detail: str | None = None
    http_status: int | None = None
    check: Check | None = None
    duration_s: float = 0.0
    rule_id: str | None = None  # the rule a refusal names
    #: In `block`: the call is refused — (HTTP status, code); None when it goes on. Always None in Monitor.
    refusal: tuple[int, str] | None = None

    @property
    def guardrail_status(self) -> GuardrailStatus:
        if self.refusal is not None:
            return DEGRADED_STATUS if self.refusal[1] == UNAVAILABLE_CODE else INTERVENED_STATUS
        if self.check is not None and self.check.stand_ins is not None and self.check.stand_ins.replaced:
            return INTERVENED_STATUS  # the request went on with values replaced
        if self.check is not None and self.check.flagged:
            return FLAGGED_STATUS
        if self.check is not None and self.check.coverage_state == "degraded":
            return DEGRADED_STATUS
        return GUARDRAIL_STATUS[self.result]

    @property
    def guardrail_action(self) -> str | None:
        """For LiteLLM's `guardrail_action`, which its logs keep unredacted: `BLOCKED` for a refused call, the route's
        action of a completed check otherwise; None where no check was made and the call goes on."""
        if self.refusal is not None:
            return BLOCKED_ACTION
        return GUARDRAIL_ACTION if self.check is not None else None

    @property
    def violation_categories(self) -> list[str] | None:
        """For LiteLLM's `violation_categories`, which its logs keep unredacted: the rule types of what the check
        found; None where it found nothing or no check was made."""
        return list(self.check.categories) if self.check is not None and self.check.categories else None

    def diagnostics(self) -> dict[str, object]:
        """For LiteLLM's standard guardrail log: no text. What the check found (`would`), what happened to the call
        (`effective` — always `allow`: Monitor changes nothing) and whether a detector degraded are separate."""
        effective = "allow" if self.refusal is None else "block"
        if self.refusal is None and self.check is not None and self.check.stand_ins is not None:
            effective = "stand_ins"  # the call went on with the server's texts in place
        out: dict[str, object] = {
            "adapter": "collieai-native",
            "phase": self.phase,
            "result": self.result,
            "effective": effective,
        }
        if self.refusal is not None:
            out["refusal"] = self.refusal[1]
        if self.check is not None:
            out["would"] = self.check.would_outcome
            out["degraded"] = self.check.coverage_state == "degraded"
            out["collieai"] = self.check.diagnostics
        else:
            out["reason"] = self.reason
            if self.detail is not None:
                out["detail"] = self.detail
            if self.http_status is not None:
                out["http_status"] = self.http_status
            if self.rule_id is not None:
                out["rule_id"] = self.rule_id
        return out


class Observer:
    def __init__(
        self,
        config: AdapterConfig,
        *,
        litellm_version: str | None = None,
        client: httpx.AsyncClient | None = None,
        counters: Counters | None = None,
        name: str | None = None,
        stand_ins: Callable[[], bool] | None = None,
    ) -> None:
        """`name` — the guardrail's name in LiteLLM, for its warnings: a proxy may have more than one CollieAi
        guardrail. `stand_ins` — asked at every observation: in block, whether the glue applies the stand-ins a check
        answers now, so the server may send them; never without it."""
        self.config = config
        self.name = name
        self._named = named(name)
        self.counters = counters if counters is not None else Counters()
        self._stand_ins = stand_ins
        self._sender = Sender(
            adapter_version=__version__,
            litellm_version=litellm_version,
            budget_ms=config.budget_ms,
            enforcement=config.enforcement_mode,
        )
        # made here, not on the first call: two first calls at once would otherwise make two. httpx binds a client
        # to no event loop until it connects.
        self._client = client if client is not None else new_client()
        self._headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"collieai-litellm-guardrail/{__version__}",
        }
        self._warned: dict[tuple[str, str], tuple[float, int]] = {}

    async def aclose(self) -> None:
        await self._client.aclose()

    async def observe_request(
        self, request: Mapping[str, object], *, call_type: str | None, facts: CallFacts, count: bool = True
    ) -> Outcome:
        """`call_type` — LiteLLM's type of the call; None, not known, is outside the supported profile."""
        started = asyncio.get_running_loop().time()
        tally = self.counters if count else Counters()
        tally.add(PRE_CALL, "hook_calls")
        try:
            reason = request_outside_reason(request, call_type)
            if reason is None and self.config.enforce:
                reason = output_outside_reason(request)
        except Exception:
            reason = "malformed"
        if reason is not None:
            return self._outside(tally, PRE_CALL, reason, started, call_type=call_type)
        tally.add(PRE_CALL, "eligible")
        try:
            sender = self._sender_now()
            payload = pre_call_payload(request, self._sent_facts(facts), sender)
            return await self._exchange(tally, PRE_CALL, payload, started, sender=sender)
        except asyncio.CancelledError:
            self._cancelled(tally, PRE_CALL)
            raise
        except Exception as error:  # nothing else escapes the hook
            return self._bypass(tally, PRE_CALL, "adapter_error", started, detail=type(error).__name__)

    async def observe_response(
        self,
        request: Mapping[str, object],
        response: object,
        *,
        call_type: str | None,
        facts: CallFacts,
        count: bool = True,
        stand_in_state: str | None = None,
    ) -> Outcome:
        """`call_type` — the same call's type as pre-call had it: the request alone does not say whether the call
        was a Chat Completion. `stand_in_state` — the sealed table pre-call kept, sent back so the server restores
        the reply."""
        started = asyncio.get_running_loop().time()
        tally = self.counters if count else Counters()
        tally.add(POST_CALL, "hook_calls")
        text: str | None = None
        try:
            reason = request_outside_reason(request, call_type)
            if reason is None:
                text, reason = response_text(response)
        except Exception:
            reason = "malformed"
        if reason is not None or text is None:
            return self._outside(tally, POST_CALL, reason or "malformed", started, call_type=call_type)
        tally.add(POST_CALL, "eligible")
        try:
            sender = self._sender_now()
            if self.config.enforce and stand_in_state is not None and not sender.stand_ins:
                # block: pre-call applied stand-ins, and LiteLLM now drops what the guardrail returns (an option set
                # between the phases): the caller would get the stand-ins as the model's answer. Never in Monitor,
                # where a post-call-only guardrail takes the state from the caller's metadata.
                return self._bypass(tally, POST_CALL, "capability", started, detail=STAND_INS_UNSUPPORTED)
            payload = post_call_payload(
                request,
                text,
                self._sent_facts(facts),
                sender,
                stand_in_state=stand_in_state,
                json_response=json_response(request),
            )
            return await self._exchange(tally, POST_CALL, payload, started, sender=sender)
        except asyncio.CancelledError:
            self._cancelled(tally, POST_CALL)
            raise
        except Exception as error:
            return self._bypass(tally, POST_CALL, "adapter_error", started, detail=type(error).__name__)

    def _sender_now(self) -> Sender:
        """What this observation says about the adapter: whether it applies stand-ins is decided now, in block only."""
        applies = self.config.enforce and self._stand_ins is not None and self._stand_ins()
        return replace(self._sender, stand_ins=applies)

    def _sent_facts(self, facts: CallFacts) -> CallFacts:
        """The facts as they may leave: the conversation ID only when the operator turned its forwarding on,
        whatever the caller of the observer put in."""
        return facts if self.config.forward_conversation_id else replace(facts, conversation_id=None)

    async def _exchange(
        self, tally: Counters, phase: str, payload: dict[str, object], started: float, *, sender: Sender
    ) -> Outcome:
        loop = asyncio.get_running_loop()
        deadline = started + self.config.deadline_ms / 1000
        body = encode(payload)
        if len(body) > self.config.max_body_bytes:
            return self._bypass(tally, phase, "limit", started, detail="body_over_limit")
        sent = await post_once(
            self._client,
            url=self.config.url,
            headers=self._headers,
            body=body,
            deadline=deadline,
            max_reply_bytes=MAX_REPLY_BYTES,
            on_attempt=lambda: tally.add(phase, "attempted"),  # by the transport: the POST started
        )
        if isinstance(sent, Failure):
            return self._bypass(tally, phase, sent.reason, started, detail=sent.detail)
        parsed: Check | Rejected | None = None
        reason: str = "protocol"
        detail: str | None = None
        rule_id: str | None = None
        if sent.status == 200:
            parsed = parse_check(sent.body, phase=phase, enforce=self.config.enforce, stand_ins=sender.stand_ins)
            detail = parsed.detail if isinstance(parsed, Rejected) else None
        elif 200 <= sent.status < 300:
            detail = "status"
        else:
            reason = error_reason(sent.status, sent.body)
            detail, rule_id = error_detail(sent.body)
        # a reply read after the deadline is no answer, whatever it says: a late result is not a check
        if loop.time() > deadline:
            return self._bypass(tally, phase, "timeout", started, detail="late", http_status=sent.status)
        if not isinstance(parsed, Check):
            return self._bypass(tally, phase, reason, started, detail=detail, http_status=sent.status, rule_id=rule_id)
        tally.add(phase, "completed")
        refusal = None
        if parsed.blocked:
            tally.add(phase, "blocked")
            refusal = (400, BLOCK_CODES[phase])
        logger.debug("collieai guardrail %s: completed, coverage %s", phase, parsed.coverage_state)
        return Outcome(
            phase, "completed", check=parsed, http_status=200, duration_s=loop.time() - started, refusal=refusal
        )

    def _cancelled(self, tally: Counters, phase: str) -> None:
        # the caller's own cancellation, not a fault of the adapter or the server: counted, never warned about
        tally.add_reason(phase, "bypass", "cancelled")
        logger.debug("collieai guardrail %s: the call was cancelled during the check", phase)

    def _outside(
        self, tally: Counters, phase: str, reason: str, started: float, *, call_type: str | None = None
    ) -> Outcome:
        tally.add_reason(phase, "outside", reason)
        refusal = None
        if self.config.enforce and call_type not in UNCHECKED_CALL_TYPES:
            refusal = (400, UNSUPPORTED_CODES[phase])
            tally.add_reason(phase, "refused", refusal[1])
        logger.debug("collieai guardrail %s: outside the supported profile (%s), not sent", phase, reason)
        return Outcome(
            phase, "outside", reason=reason, duration_s=asyncio.get_running_loop().time() - started, refusal=refusal
        )

    def _bypass(
        self,
        tally: Counters,
        phase: str,
        reason: str,
        started: float,
        *,
        detail: str | None = None,
        http_status: int | None = None,
        rule_id: str | None = None,
    ) -> Outcome:
        tally.add_reason(phase, "bypass", reason)
        refusal = None
        if self.config.enforce:
            refusal = (400, UNSUPPORTED_CODES[phase]) if reason in REQUEST_REASONS else (503, UNAVAILABLE_CODE)
            tally.add_reason(phase, "refused", refusal[1])
        if tally is self.counters:  # a call's; a synthetic check counts apart, and the heartbeat reports it
            self._warn(phase, reason, detail, http_status, rule_id)
        return Outcome(
            phase,
            "bypass",
            reason=reason,
            detail=detail,
            http_status=http_status,
            duration_s=asyncio.get_running_loop().time() - started,
            rule_id=rule_id,
            refusal=refusal,
        )

    def _warn(self, phase: str, reason: str, detail: str | None, http_status: int | None, rule_id: str | None) -> None:
        now = time.monotonic()
        last, held = self._warned.get((phase, reason), (float("-inf"), 0))
        if now - last < WARNING_INTERVAL_S:
            self._warned[(phase, reason)] = (last, held + 1)
            return
        self._warned[(phase, reason)] = (now, 0)
        logger.warning(
            "collieai guardrail %s: observation bypassed (%s, detail=%s, http_status=%s, rule_id=%s); %s"
            " (%d more held back since the last warning)%s",
            phase,
            reason,
            detail,
            http_status,
            rule_id,
            "the call is refused (enforcement_mode: block)" if self.config.enforce else "the call goes on unchanged",
            held,
            self._named,
        )
