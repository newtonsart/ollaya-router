# Ollaya Router for Hermes

Local, multidimensional model and reasoning-effort routing for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

**Development preview (0.4.0).** Manual and Shadow are implemented; Auto is experimental and gated. Not yet listed in the Hermes catalog or endorsed by Nous Research.

## Features

- Local decision inference through Ollaya; choose any compatible installed model. Model selection and thinking are independent. Intent and reasoning signals are compared before automatic routing.
- Shadow suggests a route without calling a second LLM or modifying the chosen model.
- Native Hermes hooks, middleware, slash commands and optional Desktop SDK controls.
- Ollaya manages model loading, hardware and memory; requests use a 60-second keep-alive and fail open.
- Read-only quota awareness through Hermes's public usage API.

## Requirements

Hermes >= 0.23.5, Python >= 3.11, and [Ollaya](https://ollaya.dev/) running on the same host at 127.0.0.1:11435. Install a compatible text decision model using Ollaya. RAM, storage and acceleration depend on the chosen model. No Node.js runtime or Python packages are needed for server-side inference.

## Installation

```bash
hermes plugins install https://github.com/newtonsart/ollaya-router
hermes plugins enable ollaya-router
ollaya pull laya:multilingual
```

Install and start Ollaya first using its official installation instructions. The default example is `laya:multilingual`, but it is not required. Download any compatible text decision model using `ollaya pull NAME` and select it with `/router model NAME`. Ollaya, not this plugin, chooses the underlying inference engine supported by the model and its runtime. Clean-install testing of the Hermes package remains pending.

Start a chat and run `/router shadow`. Installation starts in Manual. If setup is incomplete, normal Hermes behavior is preserved.

| Mode | Behavior |
|---|---|
| Manual | No classification or routing changes. |
| Shadow | Recommends a route but respects the selected model and thinking. |
| Auto | Experimental; only verified same-provider Codex Responses combinations. |

Use `/router models` to list installed decision models, `/router model NAME` to select one, and `/router status`, `/router manual`, `/router shadow` or `/router auto` to control routing. Mode is profile-wide and takes effect on the next turn.

For Desktop, install the same Git package using the native plugin manager with the Desktop target selected. Remote clients must install the Desktop half locally once. Enable it from Capabilities → Plugins. The composer gains separate routing mode and installed decision-model selectors; the right status bar shows the last turn's model and effort, with the Shadow recommendation on hover. Remote Desktop integration testing is pending.

## Configuration and limitations

Defaults: `router.defaults.json`. Runtime settings: `plugin-data/ollaya-router/router.json` under the active Hermes home. The `decision_model` field selects an installed Ollaya model. Ollaya owns model downloads and storage; the plugin never downloads weights. Switching decision models in Auto reverts to Shadow. Each decision model and variant must be validated individually before adding its name to `verified_decision_models`.

Sample model capability ranks and supported efforts are provisional policy inputs, not measured benchmarks or proof of account access. All combinations start unverified. Auto is blocked until the selected decision model and an LLM/effort pair are verified. It also abstains on ambiguous or conflicting intent signals. Shadow may display tentative suggestions. Never mark pairs verified without testing account access and compatibility. Missing/exhausted quota preserves Hermes's existing route. Automatic cross-provider routing and multi-account pools are not supported. Shared-account quotas are not per-model budgets.

## Privacy and security

The classifier receives user text and bounded recent chat history locally. It does not send this text to a third party. All decision requests use the loopback Ollaya API, with proxies and redirects disabled. Ollaya manages model downloads separately. Shadow/Auto can request account usage via Hermes's public read-only API; the plugin never reads credential stores. No telemetry, additional network listener, self-updater or core patches.

A bounded per-profile SQLite table retains last-turn model/effort and recommendation, keyed by hashed session identifiers, without prompt text.

## Development

```bash
python3 -m unittest discover -s tests -v
node --input-type=module --check < desktop/plugin.js
hermes plugins validate .
```

Offline tests need no account, weights or network. Roadmap: clean-install and Desktop integration tests, expanded multilingual and multi-turn routing evaluation, verified account availability, batching and measured performance, provider adapters, then a reviewed catalog submission.

See [the reproducible calibration benchmark](benchmarks/README.md) for the initial synthetic evaluation and its limitations.

## Credits and license

MIT plugin source. Uses the local API of [Ollaya](https://github.com/ollaya-dev/ollaya). Individual decision models have their own licenses. No model weights or inference dependencies are redistributed.
