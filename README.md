# Ollaya Router for Hermes

Local, multidimensional model and reasoning-effort routing for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

**Development preview (0.7.7).** Manual and Shadow are implemented; Auto is experimental and gated. Not yet listed in the Hermes catalog or endorsed by Nous Research.

## Features

- Local decision inference through Ollaya; choose any compatible installed model. Model selection and thinking are independent. Intent and reasoning signals are compared before automatic routing.
- Shadow suggests a route in the background without blocking the chosen LLM or modifying its request. It uses a 45-second local classification timeout and one active classifier per plugin process; Desktop displays pending, busy, unavailable, or completed recommendations.
- Native Hermes hooks, middleware, slash commands and optional Desktop SDK controls.
- Ollaya manages model loading, hardware and memory; requests use a 60-second keep-alive and fail open.
- Hermes model inventory discovery in Shadow: selectable routes, tool/context/reasoning capabilities, known prices, subscription allowances and provider limits.

## Requirements

Hermes >= 0.23.6, Python >= 3.11, and [Ollaya](https://ollaya.dev/) running on the same host at 127.0.0.1:11435. Install a compatible text decision model using Ollaya. RAM, storage and acceleration depend on the chosen model. No Node.js runtime or Python packages are needed for server-side inference.

## Installation

[**Install in Hermes**](hermes://plugin/install?repo=newtonsart/ollaya-router&enable=1) — opens the native Desktop confirmation dialog, where you can select the agent and Desktop components separately. GitHub may strip custom protocol links; copy the URI below and open it with your system (on Windows, paste it into Win + R):

```text
hermes://plugin/install?repo=newtonsart/ollaya-router&enable=1
```

Alternatively, use Capabilities → Plugins → Install from Git and paste the repository URL.

```bash
hermes plugins install https://github.com/newtonsart/ollaya-router
hermes plugins enable ollaya-router
ollaya pull laya:multilingual
```

Install and start Ollaya first using its official installation instructions. The default example is `laya:multilingual`, but it is not required. Download any compatible text decision model using `ollaya pull NAME` and select it with `/router model NAME`. Ollaya, not this plugin, chooses the underlying inference engine supported by the model and its runtime. A clean install from Git was verified on Hermes 0.23.6.

Start a chat and run `/router shadow`. Installation starts in Manual. If setup is incomplete, normal Hermes behavior is preserved.

| Mode | Behavior |
|---|---|
| Manual | No classification or routing changes. |
| Shadow | Classifies in the background and recommends selectable models across providers; always respects the selected model and thinking. |
| Auto | Experimental; only verified same-provider Codex Responses combinations. |

Use `/router catalog` to inspect the selectable/listed LLM counts by provider, or `/router catalog PROVIDER` for discovered model details. Use `/router models` to list installed decision models, `/router model NAME` to select one, and `/router status`, `/router manual`, `/router shadow` or `/router auto` to control routing. Mode is profile-wide and takes effect on the next turn.

For Desktop, install the same Git package using the native plugin manager with the Desktop target selected. Remote clients must install the Desktop half locally once. Enable it from Capabilities → Plugins. A compact Ollaya popover beside the model picker groups the routing mode and local decision-model selection. The right status bar shows the current user turn's Shadow recommendation and effort as soon as the router has calculated it, without waiting for the assistant response (or shows its pending/unavailable status). Provider and tentative confidence remain available in the tooltip; actual-route metadata remains stored locally. Shadow starts exactly one classification per user turn, not per tool call. It does not reroute the running task. Subagents and synthetic parent-session turns (completion notices, internal notifications, auto-continue and hidden rows) are excluded. The Desktop readout retains the last valid snapshot during transient refresh errors in the same conversation and rejects regressive state reads. A late result only updates the matching turn, and the UI polls its stored state while a suggestion is pending. The native model menu marks the suggested model and effort where supported. A visual end-to-end Desktop check is pending.

## Configuration and limitations

Defaults: `router.defaults.json`. Runtime settings: `plugin-data/ollaya-router/router.json` under the active Hermes home. The `decision_model` field selects an installed Ollaya model. Ollaya owns model downloads and storage; the plugin never downloads weights. Switching decision models in Auto reverts to Shadow. Each decision model and variant must be validated individually before adding its name to `verified_decision_models`.

Sample model capability ranks and supported efforts are provisional policy inputs, not measured benchmarks or proof of account access. All combinations start unverified. Auto is blocked until the selected decision model and an LLM/effort pair are verified. It also abstains on ambiguous or conflicting intent signals. Critical consequences of error alone do not justify the highest model rank: the critical classification must be confident and corroborated by demanding reasoning, complex tools or long context. Otherwise Shadow uses a tentative recommendation with the high-precision rank and Auto abstains. Shadow may display tentative suggestions. Never mark pairs verified without testing account access and compatibility. Missing/exhausted quota preserves Hermes's existing route. Cross-provider recommendations are supported in Shadow; automatic cross-provider switching is NOT supported. Shared-account quotas are not per-model budgets. Antigravity DirectSDK uses its discovered reasoning efforts and native usage snapshot; Gemini and Claude/GPT pools are ranked separately by their tightest available window. No direct OAuth credential access. A multi-account pool is never represented by a fabricated provider-wide percentage.

### Benchmark-weighted Shadow routing

Enabled by default when model discovery is enabled (`benchmark_routing: true`). The classifier remains local: its task and complexity predictions produce a requirement vector. Two independently cached public feeds supply evidence: [LLMBenchmark.ai](https://llmbenchmark.ai) (CC BY 4.0, [API and attribution](https://llmbenchmark.ai/api)) and [Benchmark Heaven](https://benchmarkheaven.com) ([API](https://benchmarkheaven.com/api/dataset), [source terms](https://benchmarkheaven.com/about)). Benchmark Heaven's MIT license covers its code, not third-party benchmark data; original publishers' terms apply, and data are fetched into a local cache, never bundled. No prompts, account data or model IDs are sent to either service. Each cache is automatically refreshed on use after 24 hours; a failed refresh may reuse a snapshot fetched within seven days, independently of the other feed. Source retrieval dates are retained rather than treating a new dataset build as proof that every measurement is new.

The policy computes Q = sum(requirement * measured capability) / sum(requirement), on a comparable panel of task-specific benchmarks. It preserves technical tool/context constraints and excludes unsupported effort variants and exhausted quotas. Context length is only an eligibility constraint (native window class), not a weighted quality dimension; LCR benchmark scores are not imported for new snapshots. Quality ranking ignores manually configured model preferences. The joint policy evaluates supported model/effort pairs on a common effort-specific primary-task panel when at least 60% of the comparable models and at least 50% of requirement weight have effort evidence. It uses exact observations or explicitly labelled interpolation between observations, never extrapolation. If joint comparison lacks coverage, it compares model-level proxies and chooses effort from the model's own primary-task curve where available; otherwise it estimates effort from task complexity. A secondary reasoning result alone cannot justify reducing effort for a coding or agentic task. Quality coverage must be at least 65%; missing evidence is not zero.

Among candidates within 12/6/2.5 percentage points of the best comparable quality score (simple/moderate/hard), minimize estimated resource cost. The policy prefers included/free/local routes before additional billed charges. Within a billing band, known quota scarcity scales estimated cost by 100 / remaining percentage. Public prices are resource proxies for included subscriptions, not actual marginal charges. Comparable measured output-token consumption from the same benchmark suite is used where the entire shortlist has it; otherwise paired same-suite token ratios estimate relative effort cost, with documented ordinal factors as a last resort. No actual subscription burn rate or renewal pace is assumed. The quality band, coverage thresholds and cost proxies are provisional, not calibrated success probabilities. Recommendations remain tentative; exact effort and model-level proxies are distinguished in recorded metadata. The old separately verified same-provider Auto gate remains unchanged.

Run `/router benchmarks` or `/router benchmarks refresh` to inspect or refresh both feeds. Set `benchmark_routing: false` for the previous manually weighted Shadow policy. If neither source or the required evidence is available, Shadow abstains rather than inventing scores.

### Optional complexity rubric (experimental)

Set `benchmark_rubric: "complexity-v1"` in the profile's router.json to use
five local classification questions, with four intrinsic difficulty levels
instead of confusing difficulty with provider thinking labels. This affects
benchmark-based Shadow only. The default `legacy` retains the previous
rubric for compatibility, including for Auto. Local calibration found a
small improvement with `decima:small`; see [the evaluation](benchmarks/README.md).
Choose the decision model normally via `/router model NAME`.
The alternative classifier has shorter context; truncated decisions remain
unavailable. The experiment is not a verified automatic-routing model.

### Optional adaptive adequacy policy (experimental)

Set `benchmark_strategy: "adequacy-v1"` with `benchmark_rubric: "complexity-v1"`
to try the experimental cost-sensitive routing policy in Shadow. The alternative
`task-v2` rubric changes the task question (Spanish deliverable-focused criteria);
it is optional and regressed on fresh evaluation cases. Fixed-preset decision
models do not accept arbitrary revised questions; use their compatible rubric
(e.g. `complexity-v1` for the experimental E5 V5 preset). The default remains
`frontier` with the legacy rubric for compatibility. The adaptive policy:

- Uses the primary task with weight 1. Simple tasks have no automatic secondary
  reasoning weight; moderate/hard tasks add .25/.5–1 for reasoning if not the
  primary dimension. Alternative task scores are capped at .5 and only added
  for hard tasks when the classifier probability is at least .25. Simple tools
  add .5, complex tools add 1 and at least .5 for agentic capability.
- Prefers the first relevant metric covering at least 60% of the comparable
  candidates, with fallback to coverage selection for a missing primary metric.
  The tools panel prioritizes BFCL, Toolathlon, Tau2, browser, then AutomationBench.
  A benchmark cannot contribute twice to a panel. Joint effort coverage and
  eligibility checks are unchanged.
- For simple/moderate/hard tasks, the quality floor is respectively the median
  model score minus .12, halfway between median and maximum minus .06, and
  maximum minus .025 (floored at zero). Each model contributes once, regardless
  of how many effort variants were measured. Minimize cost within that band.
  These cohort-relative thresholds are heuristics, not success probabilities.
- For simple tasks, use the lowest supported effort (at least Low if tools are
  needed); the broad model-level benchmark is explicitly a proxy, not evidence
  of performance at the selected effort. Moderate/hard tasks still evaluate
  measured effort curves when comparable. A confident critical-risk signal
  imposes the hard quality constraint.
- Estimates ordinal difficulty using the median of the classifier distribution,
  resolving a close simple/moderate result toward simple only when simple has
  at least .4 probability and hard/exceptional together have at most .2.

See the [local evaluation](benchmarks/README.md). Neither option enables Auto,
changes actual provider requests in Shadow, or establishes real answer quality.

### Dynamic model inventory (experimental)

Shadow reads the same profile-scoped inventory as the Hermes model picker, refreshed on demand and cached for 90 seconds. Models absent from the selectable inventory, blocked by account/model limits or unavailable entitlements are excluded. The legacy policy uses configured model priors for matching routes; benchmark routing ignores these quality ranks and uses observed evidence. Unknown capabilities or effort levels are not proof of support. A provider may clamp the requested effort downstream.

Known subscription-included/free/local routes are preferred to additional metered charges; known tariffs and quota pressure inform selection. Tariffs are catalog USD per million input/output tokens, not forecasts of the actual request bill. Unknown prices are not zero, and unavailable usage is not infinite quota. Cross-provider or metadata-only suggestions remain tentative. No provider login, model switch or inference is performed just to rank models.

Hermes 0.23.6 does not yet expose a stable plugin inventory facade. `catalog.py` is an isolated compatibility adapter over the native picker and metadata helpers; the native validator emits private-import warnings (catalog rule 9). A future reviewed catalog submission needs a stable Hermes API for these capabilities. If those helpers are absent, discovery fails closed; set `discover_models: false` in runtime router.json to use the legacy manually configured Shadow catalog. Auto keeps the existing separately verified same-provider Codex gate.

## Privacy and security

The classifier receives the original user message (bounded to its last 4500 characters) and a small window of recent conversational text from the same session, once per turn. It uses up to four previous plain user/assistant messages, each capped at 160 normalized UTF-8 bytes within a conservative 400-byte content/framing budget, prioritizing the current message. Longer prompts are sent without added history. System prompts, tool calls/results, internal display rows, compressed summaries, reasoning and injected API-content sidecars are excluded. The model enforces its exact token limit; oversized inputs can still be rejected. It does not send this text to a third party. All decision requests use the loopback Ollaya API, with proxies and redirects disabled. Ollaya manages model downloads separately. Shadow/Auto can request account usage via Hermes's public read-only API; the plugin never reads credential stores. No telemetry, additional network listener, self-updater or core patches.

A bounded per-profile SQLite table retains last-turn model/effort and recommendation, keyed by hashed session identifiers, without prompt text.

## Development

```bash
python3 -m unittest discover -s tests -v
node --input-type=module --check < desktop/plugin.js
node --test tests/desktop.test.mjs
hermes plugins validate .
```

Offline tests need no account, weights or network. Roadmap: clean-install and Desktop integration tests, expanded multilingual and multi-turn routing evaluation, verified account availability, batching and measured performance, provider adapters, then a reviewed catalog submission.

See [the reproducible calibration benchmark](benchmarks/README.md) for the initial synthetic evaluation and its limitations.

## Credits and license

MIT plugin source. Uses the local API of [Ollaya](https://github.com/ollaya-dev/ollaya). Individual decision models have their own licenses. No model weights or inference dependencies are redistributed.
