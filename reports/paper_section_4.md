# 4. Experimental Results & Discussion

## 4.1 Perceptual performance

The primary analysis includes 22 of 24 participants; the two who reported prior exposure are excluded under the configured analysis rule. These participants contributed 880 trials, of which 876 were valid. Each participant completed both conditions. Participants were the unit of analysis for condition means and paired contrasts; 95% confidence intervals (CIs) resample participants.

| Condition | Participants | Accuracy (%) | FPR (%) | FNR (%) | $d'$ | Criterion $c$ | Median response time per participant (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 s visibility cap | 22 | 58.36 [52.00, 64.04] | 42.37 [35.65, 50.10] | 40.91 [33.64, 48.18] | 0.404 [0.068, 0.694] | −0.013 [−0.118, 0.088] | 2267.58 [1865.80, 2713.47] |
| Unrestricted | 22 | 60.24 [54.02, 66.67] | 39.66 [31.14, 48.64] | 39.75 [32.02, 46.82] | 0.543 [0.214, 0.890] | 0.004 [−0.128, 0.126] | 3990.14 [2937.03, 5190.42] |

The mean paired accuracy difference (`3s_limit` minus `unrestricted`) was −1.87 percentage points (95% percentile-bootstrap CI [−8.27, 4.92]; paired sign-flip permutation $p=0.593$). The interval permits a practically meaningful decrease; the result is inconclusive, not evidence that the conditions are equivalent. With a preselected ±5-point equivalence margin, the 90% paired t interval [−7.97, 4.22] does not establish equivalence. A post-hoc paired t sensitivity calculation based on the observed difference SD estimates an 80%-power detectable difference of 10.40 percentage points. This is not an a priori sample-size justification.

The paired tests target mean differences using sign-flip permutation tests and participant-bootstrap CIs. Wilcoxon signed-rank statistics are supplementary; output files also report nonzero and zero pairs, ties, and matched-pairs rank-biserial effects. The sign-flip test assumes exchangeability of paired differences under the null.

## 4.2 Exposure manipulation and decision latency

The intervention caps face visibility, not response availability: after the face disappears, answer buttons remain available. Therefore, response time is decision latency and is not interchangeable with exposure duration. A response was recorded more than 3 seconds after stimulus onset on 30.9% of primary-sample trials in the capped condition and 52.5% in the unrestricted condition. The cap thus changes face visibility for many trials but does not impose a brief decision deadline.

In the unrestricted condition, valid trials answered within 3 seconds had mean participant-level accuracy of 64.35% (95% CI [54.24, 74.01]); trials answered later had accuracy of 64.69% (95% CI [56.64, 72.48]). Their paired fast-minus-slow difference was −0.57 percentage points (95% CI [−12.60, 11.32], exploratory sign-flip $p=0.928$). This post-hoc association is not a causal estimate.

The paired difference in participant median response time was −1722.56 ms (95% bootstrap CI [−2726.25, −861.65], sign-flip $p=0.0008$). The primary-sample invalid-trial rate, with all trials as the denominator, was 0.23% in the capped condition (1/440) and 0.68% in unrestricted viewing (3/440). Invalid trials were excluded from accuracy and response-time estimates but included in the invalid-trial-rate denominator.

## 4.3 Error asymmetry and response criterion

RQ2 was evaluated using the paired interaction contrast $(\mathrm{FPR}_{3s}-\mathrm{FNR}_{3s})-(\mathrm{FPR}_{\infty}-\mathrm{FNR}_{\infty})$. Its mean was +1.55 percentage points (95% participant-bootstrap CI [−7.48, 10.78], paired sign-flip $p=0.752$). The interval is wide and does not support a conclusion that the cap leaves error asymmetry unchanged.

The log-linear-corrected response criterion $c$ was −0.013 (95% CI [−0.118, 0.088]) under the cap and 0.004 (95% CI [−0.128, 0.126]) under unrestricted viewing. The paired change was −0.018 (95% CI [−0.134, 0.099], sign-flip $p=0.774$). These results are exploratory alongside the primary accuracy outcome.

## 4.4 Stimulus-aware analysis and sensitivity checks

The web experiment shuffled images within class and assigned disjoint image subsets to a participant's two conditions. Images were reused across participants, so participant-only analyses do not account for item sampling. A supplementary binomial logistic mixed model included condition, image class, block order and device as fixed effects, with crossed random intercepts for participant and stimulus. For the primary sample (876 valid trials; 22 participants; 329 observed images), the condition coefficient was −0.076 log-odds (approximate 95% variational-posterior interval [−0.271, 0.120], normal-approximation $p=0.448$). This variational-Bayes fit is supplementary and its approximation should be considered; it does not remove the limited participant sample or stimulus-pool scope. Per-image accuracy by condition is exported in `data/processed/item_accuracy.csv`.

The configured primary analysis excludes the two prior-exposure `yes` responses. Additional analyses retain all 24 participants or exclude the two `unsure` responses as a sensitivity check. Results are in `data/processed/participant_level_tests.csv`; the mixed-model sensitivity fit is in `data/processed/mixed_effects.csv`. The primary exclusion rule is not changed by the supplementary `unsure` analysis.

## 4.5 Scope and limitations

The study tests a mild 3-second visual-exposure cap, not a brief glance or response deadline. The 22-participant primary sample is imprecise, images are reused across participants, and authenticity is confounded with source: real photographs come from FFHQ while synthetic faces come from one StyleGAN3 generator. Results should therefore be limited to this sample, task and stimulus pool. The available experiment code does not establish demographic matching, ethics approval or exemption, recruitment/compensation details, or image-licensing conditions; these must be verified from study records and must not be inferred from analysis code.

## 4.6 System benchmark and reproducibility

The separate `evaluate_batch` microbenchmark runs 20 warm-ups and 30 measured runs at each of seven batch sizes. It characterizes local processing latency, not human response time or an external AI detector. Its raw input digest and environment are recorded in `data/raw/run_metadata.json`; results are summarized in `data/processed/latency_by_load.csv`. Absolute latency values depend on the machine. The analysis and figures can be regenerated with `run_all.bat` on Windows after installing dependencies.
