# Human Classification of AI-Generated Faces Under Capped Visual Exposure

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.md)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)

## Authors
- **Yugay Dmitriy** — *Student Researcher*
- **Nigay Maxim** — *Student Researcher*

---

## Project Overview & Research Aim

This repository contains an experiment platform, empirical human data, a statistical processing pipeline, and scientific visualizations for a study of human classification of real and StyleGAN3-generated face images under capped versus unrestricted visual exposure.

### Key Research Questions
- **RQ1:** Does capping face visibility at **3 seconds** change classification accuracy compared with unrestricted viewing?
- **RQ2:** Does the cap change error asymmetry, tested as $(\mathrm{FPR}_{3s}-\mathrm{FNR}_{3s})-(\mathrm{FPR}_{\infty}-\mathrm{FNR}_{\infty})$? The positive class is an AI-generated face; FPR is a real photo judged as AI and FNR is an AI face judged as real.

> **Data status.** The committed web dataset contains 24 participants and 960 initial trials (349 unique images). The primary analysis excludes two participants who reported prior exposure (22 participants, 880 trials; 876 valid trials). An additional sensitivity analysis excludes the two `unsure` responses; another retains all 24 participants. Results apply to this sample and stimulus pool.

---

## Repository Structure

```text
ai-avatar-perception-study/
├── web/                            # Web experiment for data collection (Node.js + Express), see web/README.md
├── data/
│   ├── real/                       # Real participant data imported via import_web_data.py
│   ├── raw/
│   │   ├── test_run.jsonl          # Raw system benchmark measurements (warmup & benchmark phases)
│   │   └── run_metadata.json       # Benchmark environment parameters (CPU, RAM, OS, Python)
│   ├── processed/
│   │   ├── metrics_summary.csv     # Primary-sample participant means and cluster-bootstrap CIs
│   │   ├── metrics_summary.json    # Summary with source path, participant counts, and SHA-256
│   │   ├── latency_by_load.csv     # Latency p50/p95/p99 per load level + 95% CI
│   │   ├── statistical_tests.csv   # Paired participant-level condition comparisons
│   │   ├── participant_table.csv   # Per-participant metrics across viewing conditions
│   │   ├── participant_level_tests.csv # Paired tests, sensitivity, power and equivalence outputs
│   │   ├── manipulation_checks.csv    # Exposure shares and exploratory fast/slow checks
│   │   ├── mixed_effects.csv          # Crossed participant/stimulus logistic model
│   │   └── item_accuracy.csv          # Accuracy distribution by image and condition
│   └── sample/
│       └── sample_logs.csv         # Baseline sample trial logs
├── docs/
│   └── domain_model.md             # Domain model: LaTeX equations + C4/Mermaid architecture diagrams
├── notebooks/
│   └── 01_data_analysis.ipynb      # Reproducible data analysis notebook (executed outputs)
├── reports/
│   ├── paper_section_4.md          # Finalized LaTeX/Markdown Section 4: Results & Discussion
│   └── figures/                    # Scientific plots as vector .pdf and 300 DPI .png
├── src/
│   ├── common.py                   # Config loading, directory paths, and trial validation rules
│   ├── benchmark.py                # System measurement collector (warm-up + benchmark, JSONL)
│   ├── process_data.py             # Data filtering, metric aggregation, bootstrap CIs, statistical tests
│   ├── import_web_data.py          # Validation and import pipeline from web/ to data/real/
│   ├── participant_level.py        # Participant-level paired analysis and bootstrap tests
│   ├── supplementary_analysis.py   # Exposure-share and exploratory fast/slow checks
│   ├── mixed_effects.py             # Crossed participant/stimulus logistic mixed model
│   └── visualize.py                # Publication-grade visualization suite
├── tests/
│   ├── test_pipeline.py            # Unit tests for data processing and pipeline requirements
│   ├── test_integration.py         # Integration tests for web data format and trial exclusions
│   ├── test_participant_level.py   # Unit tests for participant-level calculations
│   ├── test_prior_exposure.py      # Prior-exposure filtering and data leakage checks
│   └── test_supplementary_analysis.py # Timing and mixed-effects analyses
├── config.yaml                     # Experiment parameters (seed, load, guardrails, paths)
├── run_all.bat                      # Windows one-click analysis + figure generation
├── environment.yml / requirements.txt / Dockerfile
├── .gitignore
├── LICENSE.md
└── README.md
```

---

## Quickstart & Reproducibility Guide

The scripts automatically resolve project root paths, allowing execution from any directory. Python 3.11+ is required.

### Option 1: Native Python Environment

```bash
git clone https://github.com/DIMASUBMARINA/ai-avatar-perception-study.git
cd ai-avatar-perception-study

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

# One-click pipeline on Windows (also double-click run_all.bat in File Explorer)
run_all.bat

# Or run the same steps manually
python src/benchmark.py       # -> data/raw/test_run.jsonl, run_metadata.json
python src/process_data.py    # -> tables, paired analyses, supplementary checks and mixed model
python src/visualize.py       # -> reports/figures/*.pdf, *.png

# Execute the analysis notebook in-place
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_analysis.ipynb

python -m pytest -q           # Run test suite
```

### Option 2: Conda Environment

```bash
conda env create -f environment.yml
conda activate avatar-perception
# Windows:
run_all.bat
# macOS/Linux: run the three Python commands listed under Option 1
```

### Option 3: Docker Container

```bash
docker build -t avatar-perception .
docker run --rm --cpus=1 --memory=512m -v "$(pwd)/data:/app/data" -v "$(pwd)/reports:/app/reports" avatar-perception
```

`run_all.bat` uses `.venv\Scripts\python.exe` when that environment exists; otherwise it uses the active `python` on `PATH`. Install dependencies first (`python -m pip install -r requirements.txt`). It stops on the first failure and keeps the console open so errors are visible. It runs the local code microbenchmark, human-data analysis, and figure generation; it does not start the web server or collect new participant data. The benchmark log and metadata are regenerated on each run.

Random seeds are set through `random_seed: 42` in `config.yaml`; statistical bootstrap outputs are reproducible for a fixed input dataset and dependency environment. Timing benchmark values are machine-dependent.

### Generated analysis outputs

- `participant_level_tests.csv`: participant-level paired mean differences with percentile-bootstrap CIs and sign-flip permutation tests. Wilcoxon statistics, zero/tie counts and matched-pairs rank-biserial effects are supplementary. Accuracy sensitivity output includes a post-hoc 80%-power detectable-effect estimate and a 90% CI check against the configured ±5 percentage-point equivalence margin.
- `statistical_tests.csv`: primary paired contrasts, including the RQ2 difference-in-differences and criterion $c$.
- `manipulation_checks.csv` and `participant_timing_checks.csv`: response-after-3-second shares and exploratory unrestricted fast/slow accuracy.
- `mixed_effects.csv` and `item_accuracy.csv`: variational-Bayes logistic model with crossed participant/stimulus random intercepts and per-image accuracy by condition.

The three-second limit is a **visual exposure cap, not a response deadline**: answer buttons remain available after the face disappears. The fast/slow comparison is post hoc and descriptive, not a causal estimate. The power calculation uses the observed paired-difference SD and is not an a priori sample-size justification. Equivalence is not established unless the 90% paired t interval falls entirely within ±5 points.

The sign-flip permutation test targets the paired mean difference and assumes exchangeability of paired differences under the null. The Wilcoxon signed-rank test and its matched-pairs rank-biserial effect are retained as supplementary rank-based summaries.

---

## Web Experiment & Data Processing Pipeline

The [`web/`](web/README.md) directory contains the Node.js/Express web platform used to display stimuli to participants and record response telemetry to `web/data/participant_trials.csv`.

### 1. Importing Collected Data
Once participant trials are recorded by the web application, run the importer:
```bash
python src/import_web_data.py   # Validates structure and imports to data/real/participant_trials.csv
```

### 2. Updating Configuration & Re-running Analysis
Set the human trials source in `config.yaml`:
```yaml
dataset:
  human_trials_path: "data/real/participant_trials.csv"
```
Re-run the analysis and figures:
```bash
python src/process_data.py
python src/visualize.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_analysis.ipynb
```

---

## Results & Discussion

### Methodology and primary results

- **Participants:** 24 completed both conditions. The preregistered primary analysis excludes the two participants who reported prior exposure; the sensitivity analysis includes all participants.
- **Invalid trials:** Invalidity is reported rather than silently dropping records. The invalid-trial rate uses all trials as its denominator; it is 0.23% for `3s_limit` and 0.68% for `unrestricted`.
- **Estimates and uncertainty:** Condition means and paired mean differences use participant-level percentile-bootstrap 95% CIs ($B=2000$, seed 42). Paired mean differences are tested with sign-flip permutation tests; Wilcoxon results and rank-biserial effects are supplementary.
- **Exposure manipulation:** 30.9% of primary-sample answers in the capped condition and 52.5% in unrestricted viewing came after 3 seconds. In unrestricted viewing, fast (≤3 s) and slow (>3 s) trial accuracy was similar descriptively (paired difference −0.57 percentage points, 95% CI [−12.60, 11.32], post-hoc $p=0.928$).
- **Benchmark:** The CNNDetector figures from an earlier draft are omitted because no source or comparable evaluation protocol was provided.

| Condition | Participants | Accuracy (%) | FPR (%) | FNR (%) | $d'$ | Criterion $c$ | Median response time per participant (ms) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| 3 s visibility cap | 22 | 58.36 [52.00, 64.04] | 42.37 [35.65, 50.10] | 40.91 [33.64, 48.18] | 0.404 [0.068, 0.694] | −0.013 [−0.118, 0.088] | 2267.58 [1865.80, 2713.47] |
| Unrestricted | 22 | 60.24 [54.02, 66.67] | 39.66 [31.14, 48.64] | 39.75 [32.02, 46.82] | 0.543 [0.214, 0.890] | 0.004 [−0.128, 0.126] | 3990.14 [2937.03, 5190.42] |

The paired accuracy difference (`3s_limit` minus `unrestricted`) was −1.87 percentage points (95% bootstrap CI [−8.27, 4.92], sign-flip $p=0.593$). The 90% paired t interval [−7.97, 4.22] is not contained in the preselected ±5-point equivalence margin; equivalence is therefore not established. The post-hoc 80%-power detectable mean difference is approximately 10.40 percentage points, emphasizing the limited precision of this 22-participant sample.

For RQ2, the mean error-asymmetry difference-in-differences was +1.55 percentage points (95% bootstrap CI [−7.48, 10.78], sign-flip $p=0.752$). Criterion $c$ changed by −0.018 (95% bootstrap CI [−0.134, 0.099], sign-flip $p=0.774$). These estimates do not establish that the cap has no effect; the intervals remain compatible with meaningful differences.

The crossed logistic model estimated a 3-second-condition coefficient of −0.076 log-odds (95% approximate variational posterior interval [−0.271, 0.120], normal-approximation $p=0.448$), adjusting for face class, block order and device and including participant and stimulus random intercepts. This supplementary model uses variational inference; its approximation and the limited participant count should be considered when interpreting it.

### Table 2. Latency of the Trial-Processing Function (µs) by Load Level

These are illustrative measurements from the committed benchmark run; they change with hardware and system load.

| Load (trials/batch) | N runs | Mean ± SD | Median (p25–p75) [95% CI] | p95 | p99 | Invalid sampled trials (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 30 | 0.413 ± 0.043 | 0.40 (0.40–0.40) [0.40; 0.40] | 0.50 | 0.50 | 0.0 |
| 2 | 30 | 0.560 ± 0.113 | 0.50 (0.50–0.60) [0.50; 0.60] | 0.60 | 0.955 | 0.0 |
| 5 | 30 | 0.913 ± 0.068 | 0.90 (0.90–0.90) [0.90; 0.90] | 1.00 | 1.071 | 0.0 |
| 10 | 30 | 1.417 ± 0.059 | 1.40 (1.40–1.40) [1.40; 1.40] | 1.50 | 1.571 | 0.333 |
| 20 | 30 | 2.343 ± 0.050 | 2.30 (2.30–2.40) [2.30; 2.40] | 2.40 | 2.40 | 0.0 |
| 50 | 30 | 5.153 ± 0.073 | 5.10 (5.10–5.20) [5.10; 5.20] | 5.30 | 5.30 | 0.067 |
| 100 | 30 | 9.870 ± 0.095 | 9.90 (9.80–9.90) [9.80; 9.90] | 10.00 | 10.00 | 0.167 |

### Figures

![Perception Study Main Metrics](reports/figures/fig1_perception_metrics.png)
*Fig. 1. Human perception summary with participant-clustered 95% confidence intervals.*

![Latency Plot](reports/figures/fig1_latency_vs_load.png)
*Fig. 2. Latency percentiles (p50/p95/p99) vs. load on log-log scale with 95% bootstrap CIs.*

![Distribution Boxplot](reports/figures/fig2_distribution_boxplot.png)
*Fig. 3. Valid response-time distributions in the primary sample; points represent trials and the mean CI resamples participants.*

![Accuracy Comparison](reports/figures/fig3_accuracy_comparison.png)
*Fig. 4. Detection accuracy with 95% CIs relative to chance (50%).*

![Error Asymmetry](reports/figures/fig4_error_asymmetry.png)
*Fig. 5. Error asymmetry (FPR vs FNR) with 95% CIs.*

![Paired Error Asymmetry Interaction](reports/figures/fig5_error_asymmetry_interaction.png)
*Fig. 6. Participant-paired FPR−FNR contrast by condition; the annotated difference-in-differences is the RQ2 estimand.*

---

## Domain Model & Paper Documentation

Formal metric definitions, LaTeX equations, notation tables, and pipeline architecture diagrams are located in [`docs/domain_model.md`](docs/domain_model.md). The complete publication section is stored in [`reports/paper_section_4.md`](reports/paper_section_4.md).

```mermaid
flowchart LR
    S[("web/participant_trials.csv")] --> I["import_web_data.py"]
    I --> R[("data/real/participant_trials.csv")]
    R --> P["process_data.py"]
    P --> PL["participant_level.py"]
    P --> ME["mixed_effects.py"]
    P --> X["supplementary_analysis.py"]
    P --> M[("data/processed/*.csv")]
    PL --> M
    ME --> M
    X --> M
    M --> V["visualize.py"] --> F[("reports/figures/")]
```

---

## Task Compliance Checklist

| Requirement | Where implemented |
| :--- | :--- |
| Raw measurements with warm-up filter & benchmark (≥ 100 records) | `src/benchmark.py` → `data/raw/test_run.jsonl` |
| Load configuration parameters & metadata logging | `config.yaml`, `data/raw/run_metadata.json` |
| Processing pipeline (median, p95, p99, participant-clustered CIs, invalid-trial-rate guardrail) | `src/process_data.py` → `data/processed/*.csv` |
| Exposure manipulation and post-hoc fast/slow checks | `src/supplementary_analysis.py` → `data/processed/manipulation_checks.csv` |
| Crossed participant/stimulus mixed-effects model and item accuracy | `src/mixed_effects.py` → `data/processed/mixed_effects.csv`, `item_accuracy.csv` |
| Reproducible notebook (executed outputs, seed 42, Markdown narrative) | `notebooks/01_data_analysis.ipynb` |
| Scientific figures (unit labels, 95% CIs, paired RQ2 plot, colorblind palette, PDF & 300 DPI PNG) | `src/visualize.py` → `reports/figures/` |
| Formal domain model (LaTeX formulas + Mermaid diagram) | `docs/domain_model.md` |
| Publication-ready paper section | `reports/paper_section_4.md` |
| Automated test suite | `tests/test_pipeline.py` |

---

## Citation & License

```bibtex
@misc{yugay_nigay_avatar_perception_2026,
  author       = {Yugay, Dmitriy and Nigay, Maxim},
  title        = {Human Classification of AI-Generated Faces Under Capped Visual Exposure},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/DIMASUBMARINA/ai-avatar-perception-study}}
}
```

The project is distributed under the [MIT](LICENSE.md) license.