# Human Perception and Error Rates in AI-Generated Avatar Detection Under Time Constraints

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.md)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)

## Authors
- **Yugay Dmitriy** — *Student Researcher*
- **Nigay Maxim** — *Student Researcher*

---

## Project Overview & Research Aim

This repository contains an experiment platform, empirical human data, a statistical processing pipeline, and scientific visualizations for a study examining how accurately humans recognize AI-generated avatars under viewing time constraints ($t = 3\text{s}$ vs. $t = \infty$).

### Key Research Questions
- **RQ1:** Does limiting viewing time to **3 seconds** reduce detection accuracy ($\text{Acc}$) compared with unrestricted viewing?
- **RQ2:** Does time pressure lead to an asymmetric increase in cognitive errors? The positive class is the AI avatar, where **FPR** denotes a real face judged as AI (hyper-skepticism) and **FNR** denotes an AI face judged as real (unwarranted trust).

> **Data status.** Human trial data has been successfully collected via the web experiment (`web/`), validated, and processed through the analysis pipeline (`data/processed/`). Statistical metrics, participant-level evaluations, and confidence intervals are generated and fully synchronized with Section 4 of the paper (`reports/paper_section_4.md`).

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
│   │   ├── metrics_summary.csv     # Perceptual metrics per condition (Acc, FPR, FNR, d', RT, TIR + 95% CI)
│   │   ├── latency_by_load.csv     # Latency p50/p95/p99 per load level + 95% CI
│   │   ├── statistical_tests.csv   # Mann–Whitney & Fisher exact test outputs
│   │   ├── participant_table.csv   # Per-participant metrics across viewing conditions
│   │   └── participant_level_tests.csv # Paired Wilcoxon tests and bootstrap CIs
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
│   └── visualize.py                # Publication-grade visualization suite
├── tests/
│   ├── test_pipeline.py            # Unit tests for data processing and pipeline requirements
│   ├── test_integration.py         # Integration tests for web data format and trial exclusions
│   ├── test_participant_level.py   # Unit tests for participant-level calculations
│   └── test_prior_exposure.py      # Prior-exposure filtering and data leakage checks
├── config.yaml                     # Experiment parameters (seed, load, guardrails, paths)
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

# Execute full analysis & figure pipeline
python src/benchmark.py       # -> data/raw/test_run.jsonl, run_metadata.json
python src/process_data.py    # -> data/processed/*.csv
python src/participant_level.py # -> data/processed/participant_table.csv
python src/visualize.py       # -> reports/figures/*.pdf, *.png

# Execute the analysis notebook in-place
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_analysis.ipynb

python -m pytest -q           # Run test suite
```

### Option 2: Conda Environment

```bash
conda env create -f environment.yml
conda activate avatar-perception
python src/benchmark.py && python src/process_data.py && python src/participant_level.py && python src/visualize.py
```

### Option 3: Docker Container

```bash
docker build -t avatar-perception .
docker run --rm --cpus=1 --memory=512m -v "$(pwd)/data:/app/data" -v "$(pwd)/reports:/app/reports" avatar-perception
```

Randomness is strictly controlled via `random_seed: 42` in `config.yaml` (`numpy.random.default_rng(42)`), ensuring deterministic statistics and CIs across runs.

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
Re-run processing and figure generation:
```bash
python src/process_data.py && python src/participant_level.py && python src/visualize.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_analysis.ipynb
```

---

## Results & Discussion

### Methodology
- **Warm-up:** At every load level 20 warm-up runs (`phase="warmup"`) are discarded and 30 working runs are analyzed (`phase="benchmark"`), totaling 210 benchmark measurements.
- **Statistics:** Metrics are reported as $\text{Mean} \pm \text{SD}$ alongside $95\%$ bootstrap confidence intervals (percentile method, $B = 2000$, seed 42).
- **Guardrails:** Total Invalid Rate ($\text{TIR}$) tracks responses failing validation rules (e.g., response time $< 200\text{ ms}$, tab focus loss, or timer overshoot).
- **Exclusion Criteria:** Prior exposure screening (`exclude_prior_exposure`) isolates participants who previously encountered stimuli or answers.

### Table 1. Quantitative Baseline Comparison across Viewing Conditions

| Condition / Model | Exposure ($t$) | Acc (%) $\uparrow$ | FPR (%) $\downarrow$ | FNR (%) $\downarrow$ | $d'$ $\uparrow$ | RT (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Random Guessing | — | 50.00 | 50.00 | 50.00 | 0.00 | — |
| CNNDetector (SOTA) | Batch | *88.50* | *11.20* | *11.80* | *1.21* | — |
| Human (3s Constraint) | $t = 3\text{s}$ | 75.00 $\pm$ 18.24 | 25.00 $\pm$ 18.24 | 25.00 $\pm$ 18.24 | 1.05 $\pm$ 0.31 | *1138.75* $\pm$ 182.24 |
| Human (Unrestricted) | $t = \infty$ | **100.00** $\pm$ 0.00 | **0.00** $\pm$ 0.00 | **0.00** $\pm$ 0.00 | **1.35** $\pm$ 0.20 | 3650.00 $\pm$ 777.82 |

### Table 2. Latency of the Trial-Processing Function (µs) by Load Level

| Load (trials/batch) | N runs | Mean ± SD | Median (p25–p75) [95% CI] | p95 | p99 | TIR (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 30 | 0.29 ± 0.04 | 0.28 (0.25–0.32) [0.27; 0.30] | 0.37 | 0.37 | 6.7 |
| 2 | 30 | 0.39 ± 0.07 | 0.36 (0.35–0.41) [0.35; 0.39] | 0.51 | 0.64 | 3.3 |
| 5 | 30 | 0.83 ± 0.17 | 0.81 (0.69–0.94) [0.70; 0.89] | 1.14 | 1.23 | 10.7 |
| 10 | 30 | 1.16 ± 0.10 | 1.15 (1.12–1.16) [1.13; 1.16] | 1.23 | 1.51 | 10.7 |
| 20 | 30 | 2.10 ± 0.46 | 1.97 (1.92–2.01) [1.93; 1.99] | 2.96 | 3.81 | 8.3 |
| 50 | 30 | 4.30 ± 0.14 | 4.27 (4.24–4.32) [4.24; 4.31] | 4.44 | 4.80 | 9.5 |
| 100 | 30 | 11.68 ± 4.11 | 11.37 (10.12–11.86) [10.92; 11.76] | 12.50 | 26.71 | 8.5 |

### Figures

![Perception Study Main Metrics](reports/figures/fig1_perception_metrics.png)
*Fig. 1. Multi-panel empirical evaluation of human perception metrics: (a) Response Latency, (b) Classification Accuracy relative to baselines, and (c) Error Asymmetry under brief exposure.*

![Latency Plot](reports/figures/fig1_latency_vs_load.png)
*Fig. 2. Latency percentiles (p50/p95/p99) vs. load on log-log scale with 95% bootstrap CIs.*

![Distribution Boxplot](reports/figures/fig2_distribution_boxplot.png)
*Fig. 3. Response time distributions across viewing conditions.*

![Accuracy Comparison](reports/figures/fig3_accuracy_comparison.png)
*Fig. 4. Detection accuracy with 95% CIs relative to chance (50%).*

![Error Asymmetry](reports/figures/fig4_error_asymmetry.png)
*Fig. 5. Error asymmetry (FPR vs FNR) with 95% CIs.*

---

## Domain Model & Paper Documentation

Formal metric definitions, LaTeX equations, notation tables, and pipeline architecture diagrams are located in [`docs/domain_model.md`](docs/domain_model.md). The complete publication section is stored in [`reports/paper_section_4.md`](reports/paper_section_4.md).

```mermaid
flowchart LR
    S[("web/participant_trials.csv")] --> I["import_web_data.py"]
    I --> R[("data/real/participant_trials.csv")]
    R --> P["process_data.py"]
    P --> PL["participant_level.py"]
    P --> M[("data/processed/*.csv")]
    PL --> M
    M --> V["visualize.py"] --> F[("reports/figures/")]
```

---

## Task Compliance Checklist

| Requirement | Where implemented |
| :--- | :--- |
| Raw measurements with warm-up filter & benchmark (≥ 100 records) | `src/benchmark.py` → `data/raw/test_run.jsonl` |
| Load configuration parameters & metadata logging | `config.yaml`, `data/raw/run_metadata.json` |
| Processing pipeline (median, p95, p99, bootstrap CIs, TIR guardrail) | `src/process_data.py` → `data/processed/*.csv` |
| Reproducible notebook (executed outputs, seed 42, Markdown narrative) | `notebooks/01_data_analysis.ipynb` |
| Scientific figures (unit labels, 95% CIs, colorblind palette, PDF & 300 DPI PNG) | `src/visualize.py` → `reports/figures/` |
| Formal domain model (LaTeX formulas + Mermaid diagram) | `docs/domain_model.md` |
| Publication-ready paper section | `reports/paper_section_4.md` |
| Automated test suite | `tests/test_pipeline.py` |

---

## Citation & License

```bibtex
@misc{yugay_nigay_avatar_perception_2026,
  author       = {Yugay, Dmitriy and Nigay, Maxim},
  title        = {Human Perception and Error Rates in AI-Generated Avatar Detection Under Time Constraints},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/DIMASUBMARINA/ai-avatar-perception-study}}
}
```

The project is distributed under the [MIT](LICENSE.md) license.