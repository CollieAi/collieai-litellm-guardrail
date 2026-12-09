# CollieAi guardrail for LiteLLM

[![PyPI](https://img.shields.io/pypi/v/collieai-litellm-guardrail)](https://pypi.org/project/collieai-litellm-guardrail/)
[![CI](https://github.com/CollieAi/collieai-litellm-guardrail/actions/workflows/ci.yml/badge.svg)](https://github.com/CollieAi/collieai-litellm-guardrail/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/CollieAi/collieai-litellm-guardrail/blob/main/LICENSE)

A [LiteLLM proxy](https://docs.litellm.ai/docs/simple_proxy) guardrail that
checks each eligible chat call against your [CollieAi](https://collieai.io)
policy, before and after the model call. By default it runs in **Monitor**
mode: it never changes or blocks a call, and never delays one beyond its own
deadline. What CollieAi found goes into LiteLLM's guardrail log and
CollieAi's Logs. **Block** mode refuses the calls your policy blocks, and
replaces the values your stand-in rules protect before the model sees them:
see [Blocking](#blocking) and [Stand-ins](#stand-ins).

You need a CollieAi project and its API key (`clai_…`). Rule support is
decided by CollieAi's server execution profile, not by this adapter: read
[Your project's policy](#your-projects-policy) before you start.

- **Tested with:** LiteLLM proxy 1.102.4, 1.106.4 and 1.106.5, Python
  ≥ 3.11; other LiteLLM versions are untested. Don't use 1.102.0 or
  1.102.1: they carry the critical advisory GHSA-7hp6-4w63-5g45.
- **Depends on:** `httpx`, which LiteLLM already has. Nothing else.

## Install

Into the LiteLLM proxy's Python environment:

```bash
pip install collieai-litellm-guardrail
```

The official LiteLLM image (`ghcr.io/berriai/litellm`) has no `pip` in its
environment, so `RUN pip install …` fails with `pip: not found`. Bootstrap it
first:

```dockerfile
FROM ghcr.io/berriai/litellm:v1.102.4
RUN python3 -m ensurepip \
 && python3 -m pip install --no-cache-dir collieai-litellm-guardrail
```

Checked with the `v1.102.4`, `v1.106.0`, `v1.106.4` and `v1.106.5` images.

## Configure

In the proxy's `config.yaml`:

```yaml
guardrails:
  - guardrail_name: collieai-monitor
    litellm_params:
      guardrail: collieai_guardrail.guardrail.CollieAIGuardrail
      mode: [pre_call, post_call]
      default_on: true
      api_base: https://app.collieai.io/v1/integrations/litellm
      api_key: os.environ/COLLIEAI_API_KEY
```

| Setting | Default | Meaning |
|---|---|---|
| `api_base` | — | CollieAi's LiteLLM integration base URL. The adapter posts to `<api_base>/beta/litellm_basic_guardrail_api` |
| `api_key` | — | Your CollieAi project key, `clai_…` |
| `deadline_ms` | 2500 | Each phase's whole deadline: connection, send, reply and parse |
| `network_margin_ms` | 500 | The part of the deadline kept for the network. CollieAi gets the rest as its budget |
| `max_body_bytes` | 458752 (448 KiB) | A larger request is not sent and counts as bypass `limit`. The default matches CollieAi's narrow profile |
| `forward_conversation_id` | `false` | Forward the caller's `x-collieai-conversation-id` header, and only that header |
| `summary_interval_s` | 60 | How often each worker logs its counts |
| `synthetic_interval_s` | 300 | How often each worker runs the synthetic check; it also runs at start. `0` turns it off |
| `enforcement_mode` | `monitor` | `monitor` observes only. `block` refuses the calls your policy blocks, see [Blocking](#blocking) |

Keep `mode: [pre_call, post_call]` and `default_on: true`. Otherwise one
phase, or the calls that don't name the guardrail, are not observed. The
adapter warns about both at start.

A setting the adapter can't run with stops the proxy at start. The error
names the setting, never its value. Such settings:
- an unset `COLLIEAI_API_KEY`;
- a key that isn't `clai_…`;
- an `api_base` that isn't an http(s) URL with a host;
- an `api_base` on `http://` anywhere but this machine (`127.0.0.1`, `::1`,
  `localhost`): the key and the caller's text would cross the network
  unencrypted;
- a `mode` with anything but `pre_call` and `post_call`, also under
  `LITELLM_STRICT_GUARDRAIL_MODES=false`;
- a number out of range.

LiteLLM's own handling of a guardrail's bad setting is different: it logs
one ERROR, `Skipping guardrail …`, and starts the proxy without the
guardrail. The adapter's error is not of the kind LiteLLM skips, so the
start stops instead of running unobserved. Two cases stay LiteLLM's:
- an entry LiteLLM itself refuses — no `mode`, or a value of the wrong
  type such as `default_on: maybe` — is skipped that way before the
  adapter is built;
- a misspelled setting is passed on like any other key, so the adapter
  doesn't see it and uses the default.

In block mode the readiness guard turns the first into refused calls,
and of the second a misspelled `enforcement_mode`: see
[Blocking](#blocking). Other misspelled settings still fall back to their
defaults.

## Blocking

With `enforcement_mode: block` the adapter refuses a call instead of only
observing it. Every check that can't be made refuses its call too: read
[Capacity](#capacity), and try the policy on a test project before your
users' calls go through it.

```yaml
litellm_settings:
  callbacks: ["collieai_guardrail.guardrail.require_guardrail"]

guardrails:
  - guardrail_name: collieai-block
    litellm_params:
      # ... the entry above (the name is only a label), and:
      enforcement_mode: block
```

Block mode needs:
- `mode: [pre_call, post_call]` and `default_on: true` — not a mode by
  tags, and no LiteLLM `stream_scope` but `both`: each runs a phase only
  for some calls;
- the readiness guard, `collieai_guardrail.guardrail.require_guardrail`,
  in `litellm_settings.callbacks`.

Without them the proxy does not start.

The guard refuses every call (`503`, `CollieAi guardrail not loaded
(guardrail_not_loaded)`) while the proxy worker has no CollieAi guardrail
in block mode, and logs an ERROR that says so. One such guardrail is
enough: with two block entries, a skipped one goes unnoticed while the
other runs. LiteLLM starts without a
guardrail whose entry it refuses — no `mode`, a value of the wrong type —
and a misspelled `enforcement_mode` leaves the adapter in Monitor; with the
guard, both refuse the calls instead of letting them through unchecked.

From 1.1.2, every `NONE` CollieAi gives in block mode (a call the policy
lets through) must acknowledge stand-ins, even when the policy has no
stand-in rules: app.collieai.io's does. Update a self-hosted CollieAi
before the adapter; against one that does not, every call the policy lets
through is refused (`503`, the WARNING says `protocol`,
`detail=stand_ins_missing`). A call the policy blocks gets its `400`
(`content_blocked` before the model, `response_blocked` after it) from
either server, so test the upgrade with a call the policy allows.

The CollieAi host must allow blocking, and the project's active policy must
be in **Enforce**; otherwise every check is refused and so is every call
(`503`).

| What happens | The client gets | LiteLLM's record |
|---|---|---|
| A rule of the policy blocks the request | `400`, `Request blocked by the CollieAi policy (content_blocked)`. The model is not called | `guardrail_intervened`, `guardrail_action: "BLOCKED"`, the rule types in `violation_categories` |
| A rule blocks the model's reply | `400`, `Response blocked by the CollieAi policy (response_blocked)`. The model was called and its tokens are spent; its text is not sent | same |
| The check could not be made: CollieAi unreachable, the deadline, `busy`, any other error | `503`, `CollieAi guardrail unavailable (guardrail_unavailable)` | `guardrail_failed_to_respond`, `"BLOCKED"` |
| The request is over the limits CollieAi checks, or of a text shape it doesn't take (bypass `limit`, `shape`) | `400`, `… (unsupported_request)`; `(unsupported_response)` for the model's reply | `guardrail_intervened`, `"BLOCKED"` |
| A call outside what the adapter checks: streaming, tools, more than one choice, non-text input, audio or other non-text output asked of the model, reasoning, Responses, `/v1/messages`, pass-through routes, any other call type | `400`, `… (unsupported_request)` before the model; `(unsupported_response)` for a reply outside it, such as one with reasoning or a refusal | `guardrail_intervened`, `"BLOCKED"` |
| Embeddings, rerank, moderation | passes unchecked | `not_run` |
| Nothing blocks | the call goes on unchanged | as in Monitor |

The text of a refusal is fixed: it never names a rule or carries your
policy's block message. A `400` means do not retry; a `503` may be retried.
A call refused as outside what the adapter checks has no categories; its
code is in `guardrail_response.refusal` (`unsupported_request`), and the
summary counts it under `refused`, apart from the policy's `blocked`.

What does not block:
- **Masks.** A rule whose action is `mask` only observes in this mode: the
  text is not changed. Its finding shows as flagged, with the reason
  `surface_mask_unsupported`. Switching a policy to Enforce does not make
  its masks protect anything here; give the rule `block` if it must stop
  the call. A stand-in rule is the exception: see [Stand-ins](#stand-ins).
- **A rule left in Monitor** inside the Enforce policy observes, as in
  CollieAi.
- **A detector that failed** follows the rule's own setting: a rule set to
  block on an error blocks (its finding is an operational failure, with no
  category), one set to allow lets the call through.

To go back to observing, set `enforcement_mode: monitor`, take the guard
out of `litellm_settings.callbacks` and reload the proxy: the guard refuses
every call while no guardrail is in block mode. Turning blocking off on the
CollieAi side, or switching the policy to Monitor, refuses every call until
you do.

### Stand-ins

With guardrail 1.1.0 or later, a policy's **stand-in rules** (a `mask` rule
whose replacement is a stand-in, see CollieAi's
[pseudonymization page](https://docs.collieai.io/security-rules/detecting-pii/pseudonymization))
apply in block mode. Pre-call, CollieAi answers every message text with the
values those rules recognise replaced by stand-ins, and the adapter hands
LiteLLM the request with those texts: the model sees the stand-ins, never
the values. Post-call, CollieAi puts the values back into the model's reply,
and the adapter writes the restored text into the response; a response whose
text changed loses its `logprobs`, and a JSON reply (`json_object` or
`json_schema`) gets the values JSON-escaped. Output rules check the reply
before that, and ignore the stand-ins themselves. The texts sent are the ones
the policy's rules produce: a normalization rule's rewrite applies to them.

Between the two phases the adapter keeps CollieAi's sealed copy of the
call's association table in the request's metadata,
`collieai_stand_in_state`: only CollieAi can open it, for the same project
and call, within an hour. A value the caller writes there is dropped before
pre-call.

- CollieAi sees only the messages' text, so only that is replaced. Other
  request fields, such as `user`, go to the model as LiteLLM sends them.
- Embeddings, rerank and moderation pass unchecked in block mode, values
  included.
- With LiteLLM's `run_in_parallel` or `scan_raw_request`, LiteLLM drops what
  a guardrail returns, so the adapter cannot apply stand-ins. It says so in a
  WARNING (at start, or at the first call where LiteLLM's built-in
  `guardrail: collieai` sets the option after building the guardrail), and
  every call under a policy with a stand-in rule is refused (`503`,
  `detail=stand_ins_unsupported`). So is a call whose pre-call applied
  stand-ins when the option is set before its post-call, since the reply
  could not be restored (the WARNING says `capability`). So is every such
  call with a guardrail older than 1.1.0, and with the CollieAi deployment's
  pseudonymization turned off (`detail=pseudonymization_disabled`).
  Guardrails 1.1.0 and 1.1.1 missed the option under the built-in
  integration and let the values through: use 1.1.2 or later.
- In block mode every `NONE` from CollieAi acknowledges stand-ins
  (`collieai.stand_ins_read: true`), even when no stand-in rule acted, and
  with `run_in_parallel` or `scan_raw_request` too (LiteLLM drops what the
  guardrail returns, not its refusal). One that does not, which a CollieAi
  server that does not know stand-ins answers, is refused (`503`, the
  WARNING says `protocol`, `detail=stand_ins_missing`): that server may have
  left the values in.
  Guardrail 1.1.2 and later need a CollieAi server that sends the
  acknowledgement, as app.collieai.io does; against an older one every call
  the policy lets through is refused. Guardrails 1.1.0 and 1.1.1 ignore it.
- A known value CollieAi cannot replace, glued inside a longer word or split
  across a message's text parts or a run of consecutive messages of one
  role, refuses the call (`400`, `unsupported_request`,
  `detail=pseudonymization_egress_refused`). CollieAi reads each message's
  parts, and each whole run, joined with nothing and with a newline between
  them, as LiteLLM joins them for several providers. A value split between
  messages of two roles is not read whole.
- A pre-call that replaced values is `guardrail_intervened` in LiteLLM's
  record, with `guardrail_action: "NONE"`: the call went on, changed.

### Capacity

CollieAi's capacity for checks is shared and finite. A check that finds its
CollieAi worker busy waits for it briefly, within its budget; past that it
is refused — a `503` to the caller in block mode, a bypass `busy` or
`deadline` in Monitor. No call waits past the adapter's deadline. Before
your production traffic goes through block mode, tell CollieAi the rate you
expect.

## Your project's policy

With CollieAi's `stage1a-monitor-all-v2` server profile, which
app.collieai.io runs, the server runs every message rule selected for the
phase: Input rules for pre-call and Output rules for post-call. The adapter
has no list of rule types to run. In Monitor a finding is reported but
never changes the model request or response; in block mode a rule's block
refuses the call ([Blocking](#blocking)).

The server admits the complete selected policy before the first detector. If
one configuration is unsafe for synchronous execution or needs input the
adapter does not send, the phase is refused as a whole. In Monitor the call
goes on unchanged, and the phase is a bypass `capability`; in block mode the
call is refused (`503`). Examples include:

- an unbounded regex such as nested or variable repetition;
- more than 16 rules for one direction, or more than 8 dictionary rules;
- a dictionary rule on a dictionary group other than CollieAi's own
  `prompt-security` (`aho_group_content`), or one that would match more
  than two of its languages (`aho_group_languages`);
- a dictionary over 256 KiB, or a match mode other than `substring` with
  `whole_word` on;
- a `normalization` rule with `trim_punctuation`;
- inbound LLM conversation checking, because this adapter does not send a
  complete CollieAi conversation context.

The previous profile, `stage1a-monitor-all-v1`, admits no dictionary group,
so it refuses the Starter policy's `prompt-security` rule, and it counts a
rule that does not apply to a text (a URL check of a text without URLs) as
degraded. Servers still using the rollback profiles `stage1a-narrow-v1` or
`stage1a-wide-v1` accept only dictionary matching and normalization. The
server's `profile` diagnostic tells you which profile answered.

The bypass WARNING names what was refused and the rule:
`detail=aho_group_content, rule_id=…`. CollieAi's Logs show the check with
the error `capability:<what>`. The synthetic check at start meets the same
refusal and logs `bypass:capability` with the same detail.

**Set the policy up before you connect the proxy.** Confirm that every rule's
configuration is admitted by the server profile:

1. Keep the policy within the limits above. On a rollback server, use only
   `aho_corasick` and `normalization` without `trim_punctuation`.
2. Send a test request through the proxy. The next summary must show
   `completed` for both phases. `bypass:capability` means a rule is still
   outside what the server runs.

## What it checks

It checks foreground, non-streaming Chat Completions text with one choice.
Every other call is not sent and is counted as outside the supported profile
under one reason. In Monitor it passes through unchanged; in block mode it is
refused before the model (`400`), except embeddings, rerank and moderation,
and so is a chat call that asks the model for audio or another output than
text (`non_text_output`):

| Reason | The call |
|---|---|
| `call_type` | Is not a Chat Completion (Responses, embeddings, …), or its type is unknown |
| `streaming` | Streams |
| `multiple_choices` | Has `n > 1`, or a response has several choices |
| `tool_definitions`, `tool_calls`, `tool_message` | Carries tools |
| `non_text_input`, `non_text_output` | Carries images, audio or other non-text parts; or the response carries the model's refusal (`refusal`, any value but null), with its text or without, which the adapter does not send |
| `reasoning` | Has the model's reasoning in the request or the response (`reasoning_content`, `thinking_blocks`, `reasoning_items`, `reasoning`), which the adapter does not send |
| `content_missing` | Has no content: `null`, no parts, no choice. An empty string is content and is checked |
| `malformed` | Is not shaped like a chat call |

Each phase of an eligible call makes **one** POST to CollieAi:
- no retries and no redirects;
- the reply is read within `deadline_ms`;
- in Monitor the call itself goes on unchanged whatever happens; in block
  mode it goes on only when CollieAi answered and nothing blocked.

The phase ends one of two ways:
- **completed:** CollieAi checked every item;
- **bypass:** no check. The reason is CollieAi's typed error (`auth`,
  `not_found`, `capability`, `limit`, `shape`, `busy`, `deadline`, …) or the
  adapter's own:
  `timeout`, `transport`, `protocol`, `adapter_error`, or `cancelled` when
  the caller's call was cancelled.

A bypass is never counted as a check.

**Added latency.** Pre-call runs before the model call and post-call after
it, each with its own deadline. A call waits at most two deadlines: 5 s with
the defaults.

## LiteLLM's guardrail log

Each phase adds a `StandardLoggingGuardrailInformation` record with
`guardrail_provider: collieai`.

CollieAi names each finding's `kind`:
- `detection`: a rule found what it looks for. This is a violation, whether
  the policy is in Monitor or Enforce;
- `allow`: a rule with the `allow` action matched;
- `operational_failure`: a detector failed. The finding records that; it
  is no violation.

Only a `detection` flags the check.

**`guardrail_status`:**

| Status | When |
|---|---|
| `guardrail_flagged` | The check found a `detection`, also when some rule did not run. The call still went through unchanged; in block mode, a detection that did not block — a mask, a rule left in Monitor |
| `guardrail_failed_to_respond` | No `detection`, and some rule did not run (coverage `degraded`): no full answer. Or a bypass: no check |
| `success` | No `detection`, and every rule that applies ran |
| `not_run` | Outside the supported profile, and the call went through unchanged: in Monitor any such call, in block mode embeddings, rerank and moderation |
| `guardrail_intervened` | Block mode: the call was refused — a rule blocked it, or it is outside the supported profile or over its limits. Or pre-call replaced values with stand-ins, and the call went on |

A CollieAi server before 2026.10.23 names no kind. With it,
`guardrail_flagged` means Enforce would mask or block, as in 0.1.0.

**`guardrail_action` and `violation_categories`.** LiteLLM keeps these two
fields where its spend logs redact `guardrail_response`
(`store_prompts_in_spend_logs: false`, LiteLLM's default):

| Field | Completed check | Bypass, outside |
|---|---|---|
| `guardrail_action` | `"NONE"`: the route's own action. Monitor never acts, and this is not what Enforce would do. In block mode a refused call is `"BLOCKED"` | `null`; `"BLOCKED"` for a call block mode refused |
| `violation_categories` | The rule types of the detections, unique and sorted, for example `["aho_corasick", "structured_id"]`. `null` when nothing was detected | `null` |

A category is one of CollieAi's message rule types: `aho_corasick`,
`base64_payload`, `language_detection`, `lightweight_model`,
`llm_detection`, `normalization`, `pii_entity`, `qwen3guard_stream`, `regex`,
`structured_id`, `url_filter`, `url_reputation`; a type this version
doesn't know is `other` (1.0.0 reports `pii_entity` as `other`). Rule names are never sent: you choose them.

**`guardrail_response`** carries:
- `result` and `effective`: `allow` — always in Monitor — or `block` for a
  call block mode refused, with the refusal's code in `refusal`, or
  `stand_ins` for a call that went on with CollieAi's texts in place (with
  the counts in `collieai.stand_ins`, never the texts or the table);
- for a completed check: `would` (CollieAi's `would.outcome`: what Enforce
  of the current configuration would do; `none` in a Monitor policy),
  `degraded`, and CollieAi's diagnostics: evaluation ID, coverage with the
  rules that did not apply to the text and why (`not_applicable`), each
  finding's rule ID, type and `kind`, timings;
- for a bypass or a call outside the supported profile: `reason`, `detail`
  and `http_status`, and `rule_id` when CollieAi's refusal names a rule;
- `operation_id`, the same for both phases of a call. Pre-call puts it in
  the request's metadata as `collieai_operation_id`, with a tag only this
  worker process can make, `collieai_operation_tag`. Post-call and the
  summary's count take it back only with that tag, so an ID the caller
  writes there is never used.

It never carries text. LiteLLM's credential masker hides
`policy_fingerprint`.

In CollieAi's Logs the checks have Source `LiteLLM`. A row's LiteLLM call
id, `metadata.litellm_call_id` in LiteLLM's record, opens every row of that
call. The link fails when the call id is empty, has characters CollieAi
doesn't keep, or is longer than 128; and when a client sends one
`x-litellm-call-id` for several calls, all of them show.

LiteLLM's own request and response logging is separate from this adapter:
review what it keeps on its own.

## Logs

The adapter logs under the logger `collieai_guardrail`. It logs counts,
phases, reason codes, HTTP statuses, the rule a refusal names and the
guardrail's name. It never logs a text, the key or a call's identifiers.
Every line but the summary ends with `(guardrail <name>)`, the
`guardrail_name` of the proxy's config; the summary has it as `guardrail`.

| Line | Level |
|---|---|
| `… observation bypassed (<reason>, detail=…, http_status=…, rule_id=…)` | WARNING for a call, at most once a minute per phase and reason, with the number held back. `detail` is CollieAi's error code or the adapter's own; `rule_id` the rule a refusal names. Not for the synthetic check, which has its own line |
| `collieai guardrail summary {json}` | INFO, every `summary_interval_s` |
| `… LiteLLM logged N eligible calls and the hook has never run …` | WARNING: the guardrail is not wired for that phase |
| `collieai guardrail synthetic check: …` | INFO when both phases completed, or when CollieAi answered `busy` and the check will be repeated; WARNING with each phase's reason otherwise |
| `… LiteLLM no longer has this instance among its callbacks …` | INFO: the guardrail was deleted or rebuilt; see [Turning it off](#turning-it-off) |
| `collieai guardrail synthetic check failed in enforcement_mode block …` | ERROR: in block mode the calls are likely refused the same way (`503`) |
| `collieai guardrail readiness: no CollieAi guardrail in enforcement_mode block is loaded …` | ERROR from the readiness guard, at most once a minute per worker: every call is refused (`503 guardrail_not_loaded`); its tail names the guard, `(guardrail collieai-readiness)` |

`httpx` logs each request's URL at INFO under its own logger, which a stock
proxy does not show. It carries no key or content.

A stock proxy gives handlers only to LiteLLM's own loggers, and the INFO
lines above would show nowhere. So the adapter sets up its logger itself:
- if you haven't set a level for `collieai_guardrail`, it logs from INFO;
- if no handler up its chain takes INFO, it adds its own, on stderr, for
  the levels those handlers drop. Each line still goes out once.

With `json_logs: true` under `litellm_settings`, its lines go to LiteLLM's
JSON handler. With only the `JSON_LOGS` variable, they stay plain text
among the JSON lines.

### The summary

The summary names its guardrail (`guardrail`) and holds one object per
phase. Its counts cover the interval, per worker process:

- `hook_calls`: the hook ran;
- `eligible`: the call is in the supported profile;
- `attempted`: a POST started;
- `completed`: checks;
- `bypass`: no check, by reason;
- `outside`: outside the supported profile, by reason;
- `logged_calls`, `logged_eligible`, `logged_outside`: what LiteLLM's success
  and failure log events counted, apart from the hooks, one per call. The
  router logs every attempt of a call it retries, each with the request's
  metadata and the `operation_id` pre-call put there; the further attempts
  count as `logged_repeats`. `litellm_call_id` can't tell calls apart:
  LiteLLM takes it from the caller's `x-litellm-call-id` header, and a
  client may send one for a whole session. A call pre-call never saw has
  no `operation_id`, so each of its attempts counts as a call: a hook that
  does not run still shows. A call this guardrail refused
  (`enforcement_mode: block`) is counted when it is refused, whatever
  LiteLLM logs about it.
  `logged_outside` has the reasons above and two of its own:
  - `rejected`: the proxy itself refused the call: a bad key, a limit, a
    budget, or another guardrail's block, before the model or after it;
  - `malformed` also counts LiteLLM's background health checks of a model,
    which carry no messages.

Derived values:

- `coverage`: of the checks that ended in the interval, the share that
  completed: `completed / (completed + bypass)`. A check can start in one
  interval and end in the next, so it is not taken of `eligible`, which
  counts starts. `null` when no check ended;
- `outside_share`: calls outside the supported profile out of all the hook saw. Read it
  next to `coverage`, so excluded traffic doesn't hide behind a good one;
- `logged_unseen`: eligible calls LiteLLM logged, less those a hook saw in
  the same interval. It is approximate:
  - a call that crosses the interval's end moves it by one;
  - a call the hook saw and another guardrail then blocked takes one off.

  A value that keeps growing means some calls skip the hook.

The not-wired WARNING needs two things: the phase's hook has never run in
this worker, and LiteLLM logged eligible calls in the interval. A hook
that ran in one minute for a call LiteLLM logs in the next does not
trigger it.

`synthetic` holds the last synthetic check's result per phase.

## Checking it works

1. **Within 3 s of start**, the synthetic check posts a fixed text through
   the same client, key and deadline. It is not counted with your calls'
   traffic. Each worker waits a random part of those 3 s, so workers that
   start together seldom meet at CollieAi. If they do and CollieAi answers
   `busy`, the adapter logs it at INFO and repeats the check 1.5–3 s later,
   up to twice. A WARNING names what failed: `bypass:auth` for a wrong key,
   `bypass:not_found` when the route is off, `bypass:capability` with the
   code and the rule when the project's policy has a rule the server doesn't
   run, `bypass:transport` when the server's host can't be resolved or
   refuses the connection, `bypass:timeout` (`detail=deadline`) when it
   doesn't answer in time, `bypass:busy` when CollieAi had no free slot
   three times in a row.
2. **Within a minute of start**, each worker writes a
   `collieai guardrail summary` line. If there is none, the adapter is not
   loaded. Look for LiteLLM's ERROR `Skipping guardrail` (an entry without
   `mode`, or a value of the wrong type), or check whether something set the `collieai_guardrail` logger
   above INFO.
3. **After a test request** through the proxy, the summary shows `completed`
   for both phases.
4. **In operation**, compare `eligible` with `logged_eligible`. `coverage`
   shows how many checks completed.

## Known limits

- **The model's reasoning is not checked.** A phase that carries reasoning
  is outside the supported profile (`outside.reasoning`). A reply with
  reasoning makes post-call outside; pre-call is still checked, unless the
  request sends earlier replies' reasoning back. If your model always
  returns reasoning, post-call checks nothing, and its `coverage` is `null`.
- **The model's refusal is not checked.** LiteLLM passes a reply's refusal
  (`refusal`) on to the client beside its text, and the adapter sends only
  the text. Since 1.1.1 a reply whose `refusal` is not null makes post-call
  outside (`outside.non_text_output`), and block mode refuses it (`400`);
  1.1.0 checked such a reply by its text alone.
- **A phase holds at most 32 texts, 4,096 characters each and 16,384 in
  all.** Pre-call sends the text of every message, the history included, so
  a long conversation is bypassed as `limit`, and in block mode refused
  (`400`). These are the limits of the
  narrow profile, which app.collieai.io runs, and the default
  `max_body_bytes` matches them. A self-hosted CollieAi on the wide profile
  takes 64 texts and 131,072 characters; set `max_body_bytes: 3211264`
  there.
- **Counts are per worker process**, and they reset when the worker restarts.
- **A burst beyond CollieAi's capacity is `busy`.** A check that finds its
  CollieAi worker busy waits for it briefly, then is answered `busy`. The
  adapter counts it as a bypass, and the call goes on unchanged — in block
  mode it is refused (`503`). See [Capacity](#capacity). If the summary
  shows a lasting `busy` share, tell CollieAi support.

## Turning it off

Remove the guardrail entry and reload the proxy. Calls then go on as before.
In block mode, take the readiness guard out of `litellm_settings.callbacks`
in the same reload, or every call is refused (`503 guardrail_not_loaded`).

LiteLLM's guardrail API manages the guardrails kept in its database; this
adapter is loaded from `config.yaml` only. If LiteLLM drops an instance
from its callbacks, the instance retires within `summary_interval_s`, even
if it was dropped right after it was added:
- it logs one INFO line;
- it stops its summary and synthetic check;
- one deadline later, it closes its connections.

## Links

- Documentation: [docs.collieai.io/integrations/litellm](https://docs.collieai.io/integrations/litellm)
- Changelog: [CHANGELOG.md](https://github.com/CollieAi/collieai-litellm-guardrail/blob/main/CHANGELOG.md)
- Security: [SECURITY.md](https://github.com/CollieAi/collieai-litellm-guardrail/blob/main/SECURITY.md)
- Contributing: [CONTRIBUTING.md](https://github.com/CollieAi/collieai-litellm-guardrail/blob/main/CONTRIBUTING.md)

## License

[MIT](https://github.com/CollieAi/collieai-litellm-guardrail/blob/main/LICENSE)
