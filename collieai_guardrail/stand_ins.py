"""Stand-ins: in block mode, CollieAi replaces the values the policy's stand-in rules protect before the model call
and puts them back in the reply.

- Pre-call, the server answers every text the adapter sent in stand-in form, in the order it sent them — each
  message's string content, or each of its text parts, message by message (`text_slots`). `with_stand_ins` returns
  the request's messages with those texts in place, as new objects: the caller's own are left as they were.
- The server also answers a sealed copy of the call's association table, which the adapter keeps in the request's
  LiteLLM metadata (`STATE_KEY`) and sends back with post-call; the server opens it, and only it can. Pre-call drops
  any value the caller put there first, so post-call sends only what pre-call kept.
- Post-call, the server answers the model's text restored; `restore_response` writes it into the response's one
  choice, which then loses its `logprobs` when the text changed: they spell out the stand-ins (as on CollieAi's
  proxy).

The functions read LiteLLM's objects as well as plain mappings, like `eligibility`.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence

from collieai_guardrail.eligibility import field
from collieai_guardrail.verdict import STATE_FORM

#: Where the sealed table waits between the phases, in the request's LiteLLM metadata.
STATE_KEY = "collieai_stand_in_state"


def text_slots(messages: Sequence[object]) -> int:
    """How many texts the messages hold, as the server counts its items."""
    count = 0
    for message in messages:
        content = field(message, "content")
        count += 1 if isinstance(content, str) else len(content) if isinstance(content, list) else 0
    return count


def with_stand_ins(messages: Sequence[object], texts: Sequence[str]) -> list[dict[str, object]] | None:
    """The messages with `texts` in their text slots, in order; None when the counts differ — the server answered
    for other texts than these, so none of them is applied."""
    if text_slots(messages) != len(texts):
        return None
    remaining = iter(texts)
    out: list[dict[str, object]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            return None
        content = message.get("content")
        if isinstance(content, str):
            new_content: object = next(remaining)
        elif isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, Mapping):
                    return None
                parts.append({**part, "text": next(remaining)})
            new_content = parts
        else:
            return None
        out.append({**message, "content": new_content})
    return out


def restore_response(response: object, text: str) -> bool:
    """Write the restored `text` into the response's one choice; False when it has no place for it. A choice whose
    text changed loses its `logprobs`."""
    choices = field(response, "choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or len(choices) != 1:
        return False
    choice, message = choices[0], field(choices[0], "message")
    if message is None or not (isinstance(message, MutableMapping) or hasattr(message, "content")):
        return False
    if field(message, "content") == text:
        return True
    if isinstance(message, MutableMapping):
        message["content"] = text
    else:
        message.content = text
    if isinstance(choice, MutableMapping):
        if "logprobs" in choice:
            choice["logprobs"] = None
    elif getattr(choice, "logprobs", None) is not None:
        choice.logprobs = None
    return True


#: The reply formats whose text is JSON: OpenAI's JSON mode and Structured Outputs.
JSON_RESPONSE_FORMATS = frozenset({"json_object", "json_schema"})


def json_response(request: Mapping[str, object]) -> bool:
    """The request asked for a JSON reply: the server inserts a restored value JSON-escaped."""
    return field(request.get("response_format"), "type") in JSON_RESPONSE_FORMATS


def kept_state(metadata: object) -> str | None:
    """The sealed table pre-call kept in the request's metadata, or None."""
    state = metadata.get(STATE_KEY) if isinstance(metadata, Mapping) else None
    return state if isinstance(state, str) and STATE_FORM.fullmatch(state) else None
