# Initial calibration benchmark

Synthetic Spanish/English single-turn cases only. The effort ranges are engineering reference judgments, not ground truth or measured model quality. 12 development cases were used to compare prompt rubrics and tune the policy. 10 holdout cases were reserved until the policy was frozen. Do not tune against these holdout cases without creating a new independent test set.

Run against a locally installed Ollaya decision model:

```bash
python3 benchmarks/calibrate.py --model laya:multilingual --split all --output /tmp/laya-eval.jsonl
```

The benchmark uses Shadow policy, a simulated 84% remaining account quota, and the provisional model catalog. No external LLM inference or account credentials are needed. Output includes local classification distributions and model/effort suggestions; the fixture records the frozen baseline effort. The baseline uses the original six-dimensional classifier and unconditional one-step escalation below 0.65 confidence. The new intent dimension leaves the original classifier heads unchanged.

## Historical results (direct ONNX INT8 backend, Intel N100, 2026-12-03)

These results predate the Ollaya migration. Re-evaluate each selected Ollaya model; quantization and calibration differ.

| Split | Policy | In range | Over | Under |
|---|---|---:|---:|---:|
| Development (12) | Baseline | 6 | 5 | 1 |
| Development (12) | Intent-calibrated | 11 | 1 | 0 |
| Holdout (10) | Baseline | 2 | 5 | 3 |
| Holdout (10) | Intent-calibrated | 8 | 2 | 0 |

Development warm median: 1034 ms baseline, 1252 ms with the additional intent inference. Holdout warm median: 1187 ms. Peak classifier RSS approximately 929 MiB. These are small, uncontrolled local timing samples.

Seven of 22 suggestions were tentative (3 development, 4 holdout); Auto abstains on these, on conflicting strong signals, or missing intent. This is a conservative heuristic, not a statistically calibrated confidence probability. All provider/model/effort combinations remain unverified. Auto must remain gated.

Known holdout errors: h03 (simple rewrite) suggested xhigh due to incorrect intent and reasoning signals; h05 (string reversal) suggested medium because tools were incorrectly classified as complex. Both were labelled supported, demonstrating that supported does not mean correct. The development case d07 (basic arithmetic) was also over the reference range, but tentative. Model choice, task classification, tool needs, actual answer quality, quota consumption, long/multi-turn context and generalization are not validated by these results.

The intent gate uses the existing 0.65 confidence threshold, a tentative problem-probability threshold of 0.25, and requires at least 0.40 probability for an uncertainty-driven increase of other ordered requirements. These provisional thresholds were selected on the development set; do not infer statistical accuracy from 22 examples.

## Model-rank guard (0.4.3)

The existing precision classifier is retained. Critical precision alone now needs corroborating difficulty evidence before selecting the critical-capability model rank. Ambiguous critical classifications produce tentative Shadow suggestions and never automatically downgrade the current route. Reapplying the policy to stored historical classifications left the reasoning effort unchanged; the evaluation does not measure answer quality or establish a validated model ranking.


## Joint-routing classifier experiment (0.7.1)

A separate 16-case synthetic Spanish/English fixture includes ordinary external
lookups, writing, programming, analysis and hard technical problems. Eight
development cases were used to compare question rubrics; the eight holdout
cases were evaluated after the candidate rubric was fixed. These labels
describe intrinsic task difficulty, **not** a required model thinking level,
and are engineering judgments, not measured success probabilities.

```bash
python3 benchmarks/evaluate_joint.py --model laya:multilingual-int8 --split dev --output /tmp/laya-dev.jsonl
python3 benchmarks/evaluate_joint.py --model decima:small --rubric complexity-v1 --split holdout --output /tmp/decima-holdout.jsonl
```

Measured on an Intel N100, CPU only, December 3, 2026:

| Classifier / rubric | Dev difficulty in range | Holdout difficulty in range | Dev task | Holdout task |
|---|---:|---:|---:|---:|
| Laya multilingual INT8 / legacy | 6/8 | 4/8 | 3/8 | 5/8 |
| Decima Small / legacy | 4/8 | not evaluated | 7/8 | not evaluated |
| Decima Small / complexity-v1 | 7/8 | 5/8 | 7/8 | 5/8 |

The candidate had 2 overestimates and 1 underestimate on the holdout,
and 4/8 exact tool labels (before the logical minimum of one external
tool for research/action in routing). Holdout median raw classifier latency
was about 1.13 s versus 1.84 s for Laya. The development candidate run
did not record latency. Ordinal-head experiments on the development split
underestimated hard tasks and were not selected.

The optional `benchmark_rubric: "complexity-v1"` asks five questions,
including four levels of intrinsic difficulty instead of six model-effort
labels plus intent. Tool requirements remain distinct from difficulty.
The rubric is used only in benchmark-based Shadow. Legacy Shadow and
verified Auto still use the original seven questions. No model-specific
ranking overrides, training, or online LLM inference are involved.

The improvement is limited: 12/16 correct difficulty ranges versus 10/16,
12/16 accepted primary task labels versus 8/16. One simple coding holdout
was still classified exceptional, and two hard design cases were
underestimated across the splits. The fixture is small and not evidence
that the selected model solves each task. Decima Small supports shorter
context than Laya; truncated input must be rejected, not routed blindly.
Do not promote this experiment to Auto. Keep a fresh holdout for future tuning.


## Offline end-to-end recommendation evaluation

`evaluate_routes.py` exercises the classifier and current benchmark policy, not the
selected LLM. It uses two existing JSON cache files, a synthetic 13-model inventory
with assumed tool/context support, and simulated equal quotas (80% each), plus
three scarcity scenarios. It never queries provider inventory, account usage,
benchmark websites or an inference endpoint other than the local Ollaya API.
The reference task labels and difficulty intervals are engineering judgments.

```bash
python3 benchmarks/evaluate_routes.py --cache-dir ~/.hermes/plugin-data/ollaya-router --output /tmp/offline-routes.jsonl
# Replay classifications without even invoking Ollaya:
python3 benchmarks/evaluate_routes.py --cache-dir ~/.hermes/plugin-data/ollaya-router --input /tmp/offline-routes.jsonl --output /tmp/replay-routes.jsonl
```

December 3, 2026: 14 synthetic requests, Decima Small with complexity-v1 and
policy 0.7.3. Eight exact task-label matches and ten difficulty values in the
reference range. Median local classification latency was 1144 ms. Of eight
simple requests, seven received Low and one Medium. Model selection was still
often too expensive: two simple requests (translation and trivial C code)
selected Gemini Neon Low; the manually labelled arithmetic case did too.
No real answer was generated or evaluated. Codex-exhausted scenarios never
selected Codex. Changing the simulated quota from 80% to 10% changed seven
routes for Codex and five for the shared Gemini pool. These are policy
observations, not measured success or real subscription cost.
