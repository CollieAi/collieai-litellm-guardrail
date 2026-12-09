# Changelog

## 1.1.2 — 2026-12-08

- Security: with LiteLLM's built-in integration (`guardrail: collieai`,
  LiteLLM 1.111 and later), `run_in_parallel` or `scan_raw_request` did not
  turn stand-ins off. LiteLLM sets these options on the guardrail after
  building it, and 1.1.0 and 1.1.1 decided once, when built, that they
  applied stand-ins: they kept saying so, LiteLLM dropped the request they
  returned, and the protected values went to the model. The adapter now
  reads the options at every call, so CollieAi refuses such a policy's calls
  (`503`, `detail=stand_ins_unsupported`), as the README says. The WARNING
  about them comes at the first call when LiteLLM sets them after the start.
  The module path (`collieai_guardrail.guardrail.CollieAIGuardrail`) was not
  affected.
- Security: in block mode the adapter refuses CollieAi's `NONE` unless it
  acknowledges stand-ins (`collieai.stand_ins_read: true`), which CollieAi
  now sends with every such reply, stand-ins or none, also under LiteLLM's
  `run_in_parallel` or `scan_raw_request`: they drop what the guardrail
  returns, not its refusal. A CollieAi server that
  does not know stand-ins answers a stand-in rule's call with a plain
  `NONE`, and the adapter used to send the values on. Such a reply is now
  refused (`503`, the WARNING says `protocol`, `detail=stand_ins_missing`),
  and so is one with stand-ins from a server without CollieAi's check of
  values split across texts. This needs a CollieAi server that sends the
  acknowledgement: app.collieai.io does. Against an older one, every call
  the policy lets through is refused; a call it blocks is still `400`
  (`content_blocked` before the model, `response_blocked` after it).
  Guardrails 1.1.0 and 1.1.1 ignore the
  acknowledgement.
- Security: a call whose pre-call applied stand-ins is refused at post-call
  (`503`, the WARNING says `capability`, `detail=stand_ins_unsupported`) if
  LiteLLM set `run_in_parallel` or `scan_raw_request` on the guardrail in
  between: the reply could not be restored, and the caller would have got
  the stand-ins as the model's answer.
- CI also runs the tests on LiteLLM 1.111.0, where its built-in integration
  must import.

## 1.1.1 — 2026-12-02

- Security: a model's reply that carries a refusal (`refusal`) beside its
  text is outside what the adapter checks (`non_text_output`), as CollieAi's
  own check has it. The adapter sends CollieAi only the reply's text, and
  LiteLLM passes the refusal on to the client with it (1.102.4 and 1.106
  among the message's `provider_specific_fields`, 1.111 as its own field),
  so in 1.1.0 a reply with a refusal was checked by its text alone and the
  refusal reached the client unchecked. In block mode such a reply is now
  refused (`400`, `unsupported_response`); in Monitor it passes on unchanged
  and post-call is recorded as `not_run`, counted under
  `outside.non_text_output`. A reply whose `refusal` is null is checked as
  before. A reply with a refusal and no text, which OpenAI sends, was
  already outside; it is now counted under `non_text_output` instead of
  `content_missing`.

## 1.1.0 — 2026-11-30

- Stand-ins in block mode: when the CollieAi policy has a stand-in rule,
  the values it recognises in the messages are replaced before the model
  call and put back into the reply. The adapter tells CollieAi it applies
  them (`stand_ins`), returns the request with CollieAi's texts in place,
  keeps CollieAi's sealed association table in the request's metadata
  (`collieai_stand_in_state`) and sends it back with post-call. A pre-call
  that replaced values is `guardrail_intervened`, `effective: stand_ins`.
  A restored response loses its `logprobs`; a `json_object` or
  `json_schema` reply gets the values back JSON-escaped.
  Stand-ins whose texts do not fit the request refuse the call (`503`).
  With an earlier guardrail, CollieAi refuses such a policy's calls in block
  mode instead of letting the values through.
- `run_in_parallel` and `scan_raw_request` drop what a guardrail returns:
  with either, the adapter does not offer stand-ins and logs a WARNING at
  start.
- `pii_entity` (people and addresses, CollieAi's names rule) is a
  violation category of its own; 1.0.0 reports its findings as `other`.

## 1.0.0 — 2026-10-29

- Block mode is no longer a pilot. The README says what a call gets when
  CollieAi's capacity is reached.
- `enforcement_mode: block` does not start with a mode by tags, or with a
  LiteLLM `stream_scope` other than `both` (LiteLLM 1.106): each runs a
  phase only for some calls, and the others went through unchecked.
- In block mode a request over the limits CollieAi checks, or of a text
  shape it doesn't take (bypass `limit`, `shape`), is refused with `400`
  `unsupported_request` (`unsupported_response` for the model's reply)
  instead of `503`: the same call is refused again, so it is not one to
  retry. LiteLLM's record is `guardrail_intervened`.
- `enforcement_mode: block` needs the readiness guard,
  `collieai_guardrail.guardrail.require_guardrail`, in
  `litellm_settings.callbacks` (or `require_guardrail` in
  `litellm.callbacks` where you embed the adapter); without it the proxy
  does not start. The guard refuses every call
  (`503 guardrail_not_loaded`) while the worker has no CollieAi guardrail
  in block mode. Before, LiteLLM started without a guardrail whose entry
  it refused (no `mode`, a value of the wrong type), and a misspelled
  `enforcement_mode` left the adapter in Monitor: both let calls through
  unchecked.
- Tested with LiteLLM 1.106.5 too.

## 0.3.1 — 2026-10-27

- `enforcement_mode: block`: a refused call is counted in the summary's
  `logged_*` counts once, when it is refused. LiteLLM logs a guardrail's
  refusal differently by version (1.102.4 not at all, 1.106.4 as a call
  its proxy refused), so in 0.3.0 `logged_unseen` went below zero by the
  refused calls and a block after the model was counted as `rejected`.

## 0.3.0 — 2026-10-27

- Tested with LiteLLM 1.106.4 as well as 1.102.4.
- `enforcement_mode: block`, a pilot: the adapter refuses a call the
  CollieAi policy blocks (`400`, `content_blocked` before the model,
  `response_blocked` after it), a call it could not check (`503`,
  `guardrail_unavailable`), and a call outside what it checks (`400`,
  `unsupported_request` / `unsupported_response`) unless it is an
  embedding, rerank or moderation call. LiteLLM records a block as
  `guardrail_intervened` with `guardrail_action: "BLOCKED"`. It needs
  `mode: [pre_call, post_call]`, `default_on: true`, a CollieAi host that
  allows blocking and an Enforce policy. Masks only observe in this mode.
  `monitor`, the default, is unchanged.
- The summary counts blocks (`blocked`) and refused calls by code
  (`refused`).

## 0.2.0 — 2026-10-25

What a check found is now visible in LiteLLM, also where LiteLLM redacts the
guardrail's response.

- `guardrail_flagged` means a rule found what it looks for: a finding of kind
  `detection`. CollieAi 2026.10.23 and later name each finding's kind. A
  check in a Monitor policy that found a card number was `success` in 0.1.0,
  because Enforce of that policy would have done nothing; it is now
  `guardrail_flagged`. A rule's `allow` match and a detector that failed are
  not violations. With a server that names no kind, the status is decided as
  in 0.1.0. A reply where some findings name a kind and some don't, or with a
  kind this version doesn't know, is a bypass `protocol`.
- A check that found nothing while a rule did not run is
  `guardrail_failed_to_respond`, not `success`: it gave no full answer. One
  that found something is still `guardrail_flagged`.
- LiteLLM's record of a completed check has `guardrail_action: "NONE"` and
  `violation_categories`: the rule types of what it found. LiteLLM's spend
  logs keep both where they redact `guardrail_response`
  (`store_prompts_in_spend_logs: false`, LiteLLM's default).
- `guardrail_response` keeps each finding's `kind` and the rules that did not
  apply to the text (`coverage.not_applicable`).
- A refusal says why and for which rule: CollieAi's error code as `detail`
  (for example `aho_group_content`) and the rule's ID as `rule_id`, in
  `guardrail_response`, the bypass WARNING and the synthetic check's WARNING.
  They used to say only `capability` and `detail=None`.
- The summary names its guardrail (`guardrail`, the `guardrail_name` of the
  proxy's config), and every other line ends with `(guardrail <name>)`: two
  CollieAi guardrails in one proxy no longer look alike in the log.
- An unset key names the variable to set: `api_key is not set; … is
  COLLIEAI_API_KEY set in the proxy's environment?`. It used to say only that
  `api_key` must be a non-empty string.
- The README shows how to install into the official LiteLLM Docker image,
  which has no `pip`: `python3 -m ensurepip` first.
- Document server-side `stage1a-monitor-all-v2`, which app.collieai.io runs:
  the Starter policy's `prompt-security` dictionary group is admitted, and a
  rule that does not apply to a text is not counted as degraded.

## 0.1.0 — 2026-10-17

First public release, beta.

- A LiteLLM guardrail that sends each eligible chat completion to CollieAi
  before and after the model call, in Monitor: it never blocks or changes a
  call.
- Eligible: non-streaming Chat Completions text with one choice. Anything
  else passes through unchanged and is counted as outside, by reason.
- One request per phase under one absolute deadline; any failure leaves the
  call unchanged and is counted as a bypass, by reason.
- A summary of the counts in the proxy's log every minute, a synthetic check
  at start and every five minutes, and a count of what LiteLLM logged apart
  from the hooks.
- Runs the project's dictionary matching and normalization rules only. A
  policy with another rule type makes each check a bypass `capability`.
- Tested with LiteLLM 1.102.4.
