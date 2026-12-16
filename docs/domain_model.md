# Domain Model

Task 3 artefact (Week 9). It contains the **formalisation of the metrics (LaTeX)** — the ML/AI-track option — and a
**container diagram of the pipeline with metric measurement points** (Mermaid, the C4 option for the SE track).

## 1. Formalisation of the metrics (Signal Detection Theory)

The study examines how well a person can distinguish StyleGAN3-generated face images from real photographs under a capped visual exposure.
Each trial $i$ is described by its true label $y_i$, response $\hat{y}_i$, decision latency $r_i$, and measured face exposure $e_i$.

**Convention:** the positive class is the AI-generated face ($y=1$), the negative class is the real photograph ($y=0$).

$$
TP=\sum_i \mathbb{1}[y_i=1,\hat{y}_i=1],\quad
TN=\sum_i \mathbb{1}[y_i=0,\hat{y}_i=0],\quad
FP=\sum_i \mathbb{1}[y_i=0,\hat{y}_i=1],\quad
FN=\sum_i \mathbb{1}[y_i=1,\hat{y}_i=0]
$$

### Loss function (0–1 loss) and target metrics

$$
L(y,\hat{y}) = \mathbb{1}[y \neq \hat{y}], \qquad
Acc = 1 - \frac{1}{N}\sum_{i=1}^{N} L(y_i,\hat{y}_i) = \frac{TP+TN}{TP+TN+FP+FN}
$$

$$
FPR = \frac{FP}{FP+TN}\ \ (\text{real face judged as AI}), \qquad
FNR = \frac{FN}{TP+FN}\ \ (\text{AI face judged as real})
$$

### Sensitivity $d'$ (with the Hautus log-linear correction)

$$
HR=\frac{TP+0.5}{TP+FN+1},\qquad FAR=\frac{FP+0.5}{FP+TN+1},\qquad
d' = \Phi^{-1}(HR)-\Phi^{-1}(FAR)
$$

Response criterion, using the same log-linear correction:

$$
c=-\frac{1}{2}\left[\Phi^{-1}(HR)+\Phi^{-1}(FAR)\right]
$$

For the primary accuracy outcome, the paired contrast is $\Delta Acc=Acc_{3s}-Acc_{\infty}$.
The RQ2 error-asymmetry contrast is

$$
\Delta_{\mathrm{asym}}=(FPR_{3s}-FNR_{3s})-(FPR_{\infty}-FNR_{\infty}).
$$

### Invalid-trial rate and exposure manipulation checks

$$
\mathrm{InvalidTrialRate}=
\frac{\left|\{i:\text{trial }i\text{ is invalid}\}\right|}{N_{\mathrm{total}}}\cdot100\%,
\qquad \mathrm{InvalidTrialRate}\le15\%.
$$

The denominator includes every trial in the condition. Invalid trials are excluded from accuracy and error-rate estimates, but reported
in the invalid-trial rate. For web trials, invalidity includes responses outside the configured response-time bounds, focus loss,
and exposure overshoots. No upper response-time bound is set by default.

The three-second manipulation limits **face visibility**, not response availability. In the restricted condition the observed exposure is
the time from stimulus paint until an early response or the timer; response buttons remain available after the face disappears.
Decision latency may therefore exceed 3 s. The analysis reports the per-participant share of responses with $r_i>3000$ ms.
In the unrestricted condition, accuracy for $r_i\le3000$ ms versus $r_i>3000$ ms is exploratory and does not establish a causal
effect of decision speed.

### Latency and uncertainty

$$
\ell_{p}=Q_p(\{L_j\}),\quad p\in\{50,95,99\};\qquad
CI_{95\%}=\left[\,\hat\theta^{*}_{(0.025)},\ \hat\theta^{*}_{(0.975)}\,\right]
$$

where $\hat\theta^{*}_{(q)}$ is the $q$-quantile of the bootstrap distribution of the statistic over $B=2000$ resamples with replacement
(`numpy.random.default_rng(42)`). Human-trial confidence intervals resample participants as clusters; benchmark latency intervals
resample benchmark runs within each load level.

### Table of notation

| Symbol | Meaning | Units |
| :--- | :--- | :---: |
| $y_i \in \{0,1\}$ | True class of the stimulus (1 = AI-generated face) | — |
| $\hat{y}_i \in \{0,1\}$ | Participant's answer | — |
| $r_i$ | Decision latency from stimulus paint to response | ms |
| $e_i$ | Measured face exposure duration | ms |
| $t_{min}, t_{max}$ | Bounds of a valid response time (lower bound 200; the upper bound is optional and unset by default) | ms |
| $N_{\text{valid}}$ | Number of valid trials in the condition, used for accuracy and error-rate denominators | — |
| $N_{\text{total}}$ | Total number of trials in the condition, including invalid trials; used for invalid-trial rate | — |
| $TP, TN, FP, FN$ | Entries of the confusion matrix | — |
| $Acc$ | Detection accuracy | % |
| $FPR, FNR$ | False positive / false negative rates | % |
| $d'$ | SDT sensitivity index | — |
| $c$ | SDT response criterion (positive indicates conservative AI responses) | — |
| $\Phi^{-1}$ | Quantile function of the standard normal distribution | — |
| InvalidTrialRate | Invalid-trial share (guardrail) | % |
| $L_j$ | Latency of the `evaluate_batch` call in run $j$ | µs |
| $Q_p$ | Empirical $p$-th percentile | same as the argument |
| $B$ | Number of bootstrap iterations | — |
| $CI_{95\%}$ | 95% bootstrap confidence interval | same as the metric |

## 2. Container diagram (C4, Container level) with measurement points

```mermaid
flowchart LR
    S[("dataset.human_trials_path<br/>data/real/participant_trials.csv by default")]
    C["config.yaml<br/>seed, load, guardrails"]
    B["src/benchmark.py<br/>warm-up + benchmark runs"]
    R[("data/raw/test_run.jsonl<br/>raw measurements + phase")]
    P["src/process_data.py<br/>warm-up filter, p50/p95/p99,<br/>bootstrap 95% CI, invalid-trial rate"]
    PL["src/participant_level.py<br/>paired mean tests, RQ2 contrast,<br/>criterion c, equivalence and sensitivity"]
    X["src/supplementary_analysis.py<br/>exposure manipulation checks"]
    ME["src/mixed_effects.py<br/>crossed participant/stimulus<br/>logistic mixed model"]
    M[("data/processed/*.csv<br/>metrics_summary, latency_by_load")]
    V["src/visualize.py<br/>fig1..fig5 (.pdf + .png)"]
    F[("reports/figures/")]
    N["notebooks/01_data_analysis.ipynb<br/>reproducible analysis"]

    S --> B
    C --> B
    B -- "MP1: perf_counter_ns around evaluate_batch" --> R
    R -- "MP2: cut-off of phase=warmup" --> P
    S --> P
    C --> P
    P -- "MP3: aggregates, CIs, invalid-trial rate" --> M
    P --> PL
    PL --> M
    P --> X
    X --> M
    P --> ME
    ME --> M
    M --> V
    V --> F
    M --> N
    F --> N

    style B fill:#d4e6f1,stroke:#1b4f72
    style P fill:#d4e6f1,stroke:#1b4f72
```

### Metric collection points (Measurement Points)

| ID | Where | What is measured | Metric |
| :--- | :--- | :--- | :--- |
| MP1 | `benchmark.py`, `time.perf_counter_ns()` around `evaluate_batch` | Pure batch processing time (I/O outside the timer) | `batch_latency_us` |
| MP2 | `process_data.filter_warmup` | Cold-start cut-off | `phase == "warmup"` is discarded |
| MP3 | `process_data.aggregate_*` | Aggregation, participant-clustered human CI, bootstrap-run latency CI, invalid-trial guardrail | `p50/p95/p99`, `ci95_*`, `invalid_trial_rate_pct`, `error_rate_pct` |
