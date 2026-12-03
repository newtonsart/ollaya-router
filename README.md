# Ollaya Router for Hermes

Local, multidimensional model and reasoning-effort routing for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

**Development preview (0.6.0).** Manual and Shadow are implemented; Auto is experimental and gated. Not yet listed in the Hermes catalog or endorsed by Nous Research.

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

For Desktop, install the same Git package using the native plugin manager with the Desktop target selected. Remote clients must install the Desktop half locally once. Enable it from Capabilities → Plugins. A compact Ollaya popover beside the model picker groups the routing mode and local decision-model selection. The right status bar shows the last turn's actual model and effort alongside the Shadow suggestion (or its pending/unavailable status). A late result only updates the same turn; the UI refreshes while a suggestion is pending. The native model menu marks the suggested model and effort where supported. A visual end-to-end Desktop check is pending.

## Configuration and limitations

Defaults: `router.defaults.json`. Runtime settings: `plugin-data/ollaya-router/router.json` under the active Hermes home. The `decision_model` field selects an installed Ollaya model. Ollaya owns model downloads and storage; the plugin never downloads weights. Switching decision models in Auto reverts to Shadow. Each decision model and variant must be validated individually before adding its name to `verified_decision_models`.

Sample model capability ranks and supported efforts are provisional policy inputs, not measured benchmarks or proof of account access. All combinations start unverified. Auto is blocked until the selected decision model and an LLM/effort pair are verified. It also abstains on ambiguous or conflicting intent signals. Critical consequences of error alone do not justify the highest model rank: the critical classification must be confident and corroborated by demanding reasoning, complex tools or long context. Otherwise Shadow uses a tentative recommendation with the high-precision rank and Auto abstains. Shadow may display tentative suggestions. Never mark pairs verified without testing account access and compatibility. Missing/exhausted quota preserves Hermes's existing route. Cross-provider recommendations are supported in Shadow; automatic cross-provider switching is NOT supported. Shared-account quotas are not per-model budgets. Antigravity DirectSDK uses its discovered reasoning efforts and native usage snapshot; Gemini and Claude/GPT pools are ranked separately by their tightest available window. No direct OAuth credential access. A multi-account pool is never represented by a fabricated provider-wide percentage.

### Benchmark-weighted Shadow routing

Enabled by default when model discovery is enabled (`benchmark_routing: true`). The classifier remains local: its task and reasoning predictions produce a requirement vector. A daily, cached download from [LLMBenchmark.ai](https://llmbenchmark.ai) (CC BY 4.0, [API and attribution](https://llmbenchmark.ai/api)) supplies observed model measurements. No prompts, account data or model IDs are sent to that service. The cache is local, not bundled; a failed refresh may reuse a snapshot fetched within seven days. The source aggregates public boards whose own terms still apply.

The policy computes Q = sum(requirement * measured capability) / sum(requirement), on the same benchmark panel for eligible contenders. It uses LiveBench, CursorBench, Epoch AI, BFCL, Toolathlon, Artificial Analysis long-context and Arena text/writing measurements; Arena Elo is converted to an expected score against the cohort median. Requires a measured primary task and at least 65% requirement coverage. Unmatched model identities and missing data are not scored as zero. Technical tool/context and supported effort requirements use Hermes metadata, not manual model preferences.

The model-level scores may reflect best observed settings or an unlabelled configuration; they are not scores for the requested thinking level. Effort-specific measurements are compared within a model only when the minimum feasible effort and alternatives share an observed benchmark panel. Otherwise the classifier's minimum effort is used. All recommendations are tentative. Near-best quality tolerance (12/6/2.5 percentage points for simple/routine/hard tasks) and cost/effort/quota tie-breaks are explicit policy heuristics, not calibrated probabilities of success. Public output list price is a resource proxy for simple tasks, not the actual subscription cost. No new metered route is selected in Auto. The old manually configured, separately verified Auto gate is unchanged.

Run `/router benchmarks` or `/router benchmarks refresh` to inspect or refresh the source. Set `benchmark_routing: false` for the previous Shadow policy. If the source is unavailable or evidence insufficient, Shadow abstains rather than inventing scores. The matching and thresholds require broader calibration.

### Dynamic model inventory (experimental)

Shadow reads the same profile-scoped inventory as the Hermes model picker, refreshed on demand and cached for 90 seconds. Models absent from the selectable inventory, blocked by account/model limits or unavailable entitlements are excluded. The legacy policy uses configured model priors for matching routes; benchmark routing ignores these quality ranks and uses observed evidence. Unknown capabilities or effort levels are not proof of support. A provider may clamp the requested effort downstream.

Known subscription-included/free/local routes are preferred to additional metered charges; known tariffs and quota pressure inform selection. Tariffs are catalog USD per million input/output tokens, not forecasts of the actual request bill. Unknown prices are not zero, and unavailable usage is not infinite quota. Cross-provider or metadata-only suggestions remain tentative. No provider login, model switch or inference is performed just to rank models.

Hermes 0.23.6 does not yet expose a stable plugin inventory facade. `catalog.py` is an isolated compatibility adapter over the native picker and metadata helpers; the native validator emits private-import warnings (catalog rule 9). A future reviewed catalog submission needs a stable Hermes API for these capabilities. If those helpers are absent, discovery fails closed; set `discover_models: false` in runtime router.json to use the legacy manually configured Shadow catalog. Auto keeps the existing separately verified same-provider Codex gate.

## Privacy and security

The classifier receives user text and bounded recent chat history locally. It does not send this text to a third party. All decision requests use the loopback Ollaya API, with proxies and redirects disabled. Ollaya manages model downloads separately. Shadow/Auto can request account usage via Hermes's public read-only API; the plugin never reads credential stores. No telemetry, additional network listener, self-updater or core patches.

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
