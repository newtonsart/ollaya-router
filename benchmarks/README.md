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


## Adaptive adequacy experiment (0.7.4)

Use the same existing cache files and simulated inventory, not any provider:

```bash
python3 benchmarks/evaluate_routes.py --rubric task-v2 --strategy adequacy-v1 --cache-dir ~/.hermes/plugin-data/ollaya-router --output /tmp/adequacy.jsonl
python3 benchmarks/evaluate_routes.py --rubric task-v2 --strategy adequacy-v1 --cases benchmarks/holdout_routes.json --cache-dir ~/.hermes/plugin-data/ollaya-router --output /tmp/adequacy-comparison.jsonl
```

December 3, 2026, Decima Small; original complexity-v1/frontier versus task-v2/
adequacy-v1. Exact task label matches: 8/14 -> 10/14 on development prompts,
7/12 -> 9/12 on comparison prompts. Across the 15 labelled simple prompts,
10/15 -> 15/15 task labels correct. Effective difficulty in reference range:
10/14 -> 12/14 and 8/12 -> 9/12. The comparison prompts include some previously
used examples; results are not an independent statistical estimate of
generalization. The task rubric was selected on development prompts; the
comparison outcomes were inspected during policy design.

For an apples-to-apples resource proxy across different recommendations,
use reference output price times the fixed ordinal effort factors
[1, 1.5, 2, 3, 5, 8] times 1.25 (equal simulated 80% remaining quota).
For simple requests the total index fell from 131.25 to 66.875 on development,
and 146.875 to 72.5 on comparison prompts, or 278.125 to 139.375 overall
(-49.89%). This is not a forecast of actual token or subscription consumption.

Some complex tasks are still misclassified as action/coding, and some simple
tasks are given excessive tool or reasoning requirements. Examples of changed
recommendations (all simulated): greeting Hydrogen Medium -> Luna None;
translation Neon Low -> Luna None; simple C function Neon Low -> Sol 6.1 Low;
invoice lookup Sol 6.1 Low -> Terra Low. Deadlock diagnosis and database
recovery remain Neon High. A general explanation of mutexes got more expensive
because the revised classifier incorrectly categorized it as action. No
provider inference was run; answer quality and real quota burn remain untested.
The new policy is experimental Shadow only. Keep the frontier strategy as a
reversible fallback and collect a new independent evaluation set before Auto.


## Fresh evaluation of the 0.7.4 candidate

A further 26 synthetic prompts in `fresh_routes.json`, including four with
short preceding conversations, were labelled before testing. No changes were
made to the routing policy or rubrics during this evaluation.

```bash
python3 benchmarks/evaluate_routes.py --rubric complexity-v1 --strategy frontier --cases benchmarks/fresh_routes.json --cache-dir ~/.hermes/plugin-data/ollaya-router --output /tmp/fresh-old.jsonl
python3 benchmarks/evaluate_routes.py --rubric task-v2 --strategy adequacy-v1 --cases benchmarks/fresh_routes.json --cache-dir ~/.hermes/plugin-data/ollaya-router --output /tmp/fresh-new.jsonl
python3 benchmarks/evaluate_routes.py --strategy adequacy-v1 --cases benchmarks/fresh_routes.json --cache-dir ~/.hermes/plugin-data/ollaya-router --input /tmp/fresh-old.jsonl --output /tmp/fresh-old-adaptive.jsonl
```

Same Decima Small and simulated 13-model inventory with 80% quota remaining:

| Classifier / policy | Exact task | Simple task | Tools | Difficulty in range | Simple cost index | Other cost index |
|---|---:|---:|---:|---:|---:|---:|
| complexity-v1 / frontier | 19/26 | 9/13 | 14/26 | 18/26 | 348.4375 | 518.75 |
| complexity-v1 / adequacy-v1 | 19/26 | 9/13 | 14/26 | 17/26 | 246.25 | 419.375 |
| task-v2 / frontier | 15/26 | 7/13 | 14/26 | 18/26 | 289.0625 | 475 |
| task-v2 / adequacy-v1 | 15/26 | 7/13 | 14/26 | 17/26 | 230 | 413.125 |
| Manual labels / frontier | 26/26 | 13/13 | 26/26 | 26/26 | 189.0625 | 609.375 |
| Manual labels / adequacy-v1 | 26/26 | 13/13 | 26/26 | 26/26 | 54.375 | 590.625 |

The revised task rubric regressed on these new prompts, most notably coding
(4/5 to 0/5). Do not conclude it generalizes from the earlier comparison.
Both classifiers have substantial tool classification error. Median local
latency: 1146 ms and 1139 ms. The adaptive policy decreases the cost index,
particularly with manually labelled inputs, but does not validate answer
quality or actual subscription consumption. Some individual simple requests
still receive high thinking. With the original rubric and adaptive policy,
all 208 combinations of 26 prompts and eight simulated quota conditions
passed available-route, supported effort, unique benchmark, quality threshold,
and shuffled-catalog determinism checks. Exhausting every pool caused 26/26
abstentions. No provider inference or live quota queries were performed.

Recommendation: keep the original classifier rubric until a better rubric
passes a new evaluation; evaluate the adaptive policy separately in Shadow.


## Balanced classifier matrix (96 fresh cases)

December 3, 2026. `classifier_matrix.tsv` contains 16 synthetic cases for
each of six task labels (eight development and eight validation cases per
label). Labels were fixed before testing. `evaluate_classifier_matrix.py`
evaluates five task questions, two difficulty questions and two tools questions
plus the unchanged precision/context questions in one local request per case.
A pilot confirmed identical probabilities for the original question set with
and without additional questions. No provider inference or live usage calls.

Run in small batches:
```bash
python3 benchmarks/evaluate_classifier_matrix.py dev 0 8
python3 benchmarks/evaluate_classifier_matrix.py holdout 0 8
```
Repeat for offsets 8, 16, 24, 32, 40. Raw synthetic results are written to
/tmp; aggregate results and confusion counts are in
`classifier_matrix_results.json`.

| Task question / probability ensemble | Dev | Validation | Total |
|---|---:|---:|---:|
| Original | 33/48 | 34/48 | 67/96 |
| task-v2 | 32/48 | 29/48 | 61/96 |
| output | 17/48 | 22/48 | 39/96 |
| verbs | 23/48 | 32/48 | 55/96 |
| examples | 31/48 | 24/48 | 55/96 |
| original + examples | 35/48 | 33/48 | 68/96 |
| four English questions | 34/48 | 32/48 | 66/96 |
| original + output | 31/48 | 33/48 | 64/96 |
| all five | 33/48 | 37/48 | 70/96 |

The dev-selected ensemble (original + examples) did not improve validation.
The five-question ensemble was best only when inspecting validation, so a
fresh validation set would be needed to claim that it generalizes. Its
per-task total versus baseline: action 15/16 vs 14/16, analysis 15/16 vs 15/16,
coding 14/16 vs 11/16, conversation 7/16 vs 8/16, research 13/16 vs 13/16,
writing 6/16 vs 6/16. Exact labels are manual engineering judgments.

| Axis / question | Dev exact | Validation exact | Over (total) | Under (total) |
|---|---:|---:|---:|---:|
| difficulty original | 27 | 34 | 24 | 11 |
| difficulty concise | 30 | 26 | 31 | 9 |
| tools original | 31 | 30 | 23 | 12 |
| tools explicit | 27 | 29 | 33 | 7 |

Difficulty above compares raw ordinal class, not the policy's effective
difficulty. The full 11-question experimental matrix median local latency
was about 2.95 seconds on each split. No standalone ensemble latency was
measured here. Neither the question variants nor ensembles were deployed.
Do not optimize further on this validation set; keep the original questions
for now and investigate a separate task classifier or more capable local
decision model using a new test set. Synthetic tasks are balanced and some
are close paraphrases; performance is not a representative live accuracy rate.
