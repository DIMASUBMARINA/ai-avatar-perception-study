# 4. Experimental Results & Discussion

## 4.1 Perceptual performance

The primary analysis includes 22 of the 24 participants who completed both viewing conditions. The two participants who reported prior exposure are excluded according to the pre-specified rule in `config.yaml`; a sensitivity analysis including all participants is available in `data/processed/participant_level_tests.csv`. Each participant is the unit of analysis because each person completed both conditions.

Accuracy is the proportion of valid trials classified correctly. The positive class is an AI-generated avatar; FPR is the proportion of real photographs judged as AI, and FNR is the proportion of AI avatars judged as real. The table reports means of participant-level outcomes and 95% participant-bootstrap confidence intervals. The $d'$ values use the Hautus log-linear correction.

| Condition | Participants | Accuracy (%) | FPR (%) | FNR (%) | $d'$ | Median response time per participant (ms) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| 3 s limit | 22 | 58.36 [52.00, 64.04] | 42.37 [35.10, 50.20] | 40.91 [34.09, 48.64] | 0.404 [0.057, 0.686] | 2267.58 [1822.10, 2728.64] |
| Unrestricted | 22 | 60.24 [54.02, 66.67] | 39.66 [31.47, 48.18] | 39.75 [32.22, 47.02] | 0.543 [0.205, 0.900] | 3990.14 [2886.13, 5140.64] |

The paired accuracy difference (`3s_limit` minus `unrestricted`) was −1.87 percentage points (95% CI [−8.47, 5.12]; Wilcoxon signed-rank $W=101.5$, $p=0.6254$). This sample does not provide evidence of an accuracy difference; this non-significant result is not evidence that the conditions are equivalent. The all-participant sensitivity analysis likewise found no accuracy difference (−3.59 percentage points, 95% CI [−10.63, 3.49], $p=0.3520$). The paired difference in $d'$ was −0.138 (95% CI [−0.521, 0.216]; $p=0.4547$). FPR and FNR differences were also not statistically significant.

## 4.2 Response latency and invalid-trial guardrail

Median response time was lower in the 3-second condition. The mean paired difference between participant-level median response times was −1722.56 ms (95% CI [−2706.34, −851.06]; Wilcoxon $W=24$, $p=0.0004$). This difference is descriptive of the study sample and should not be interpreted as a causal effect independent of the experiment's block order and device context.

The primary-sample TIR, calculated over all trials including invalid ones, was 0.23% in `3s_limit` (1/440 trials) and 0.68% in `unrestricted` (3/440 trials). Invalid trials are excluded from accuracy and response-time estimates but remain in this guardrail denominator.

## 4.3 System benchmark

The separate `evaluate_batch` microbenchmark runs 20 warm-ups and 30 measured runs at each of seven batch sizes. It characterizes local processing latency, not human response time or an external AI detector. Its raw input digest and environment are recorded in `data/raw/run_metadata.json`; the results are summarized in `data/processed/latency_by_load.csv`. Absolute latency values depend on the machine and should not be compared across machines without matching environments.

## 4.4 Figures and reproducibility

All figures are generated from the current configured dataset by `src/visualize.py` and exported as vector PDF and 300-DPI PNG. Human-trial uncertainty intervals resample participants as clusters. The executed notebook, output tables, and generated figures are stored alongside this report.
