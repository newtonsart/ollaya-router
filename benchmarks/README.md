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
