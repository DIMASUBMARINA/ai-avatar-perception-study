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

> **Data status.** The committed web dataset contains 24 participants (960 trials). The primary analysis excludes the two participants reporting prior exposure; all 24 are retained in a sensitivity analysis. The notebook, generated tables, figures, and paper section are based on the configured real dataset.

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
python src/process_data.py    # -> data/processed/*.csv and participant-level analyses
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
python src/process_data.py && python src/visualize.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_analysis.ipynb
```

---

## Results & Discussion

### Methodology and primary results

- **Participants:** 24 completed both conditions. The preregistered primary analysis excludes the two participants who reported prior exposure; the sensitivity analysis includes all participants.
- **Invalid trials:** Invalidity is reported rather than silently dropping records. TIR uses all trials as its denominator; primary-sample TIR is 0.23% for `3s_limit` and 0.68% for `unrestricted`.
- **Estimates and uncertainty:** The table reports the mean of participant-level outcomes with participant-clustered 95% bootstrap CIs ($B=2000$, seed 42). Condition contrasts use paired Wilcoxon signed-rank tests.
- **Benchmark:** The CNNDetector figures from an earlier draft are omitted because no source or comparable evaluation protocol was provided.

| Condition | Participants | Accuracy (%) | FPR (%) | FNR (%) | $d'$ | Median response time per participant (ms) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| 3 s limit | 22 | 58.36 [52.00, 64.04] | 42.37 [35.10, 50.20] | 40.91 [34.09, 48.64] | 0.404 [0.057, 0.686] | 2267.58 [1822.10, 2728.64] |
| Unrestricted | 22 | 60.24 [54.02, 66.67] | 39.66 [31.47, 48.18] | 39.75 [32.22, 47.02] | 0.543 [0.205, 0.900] | 3990.14 [2886.13, 5140.64] |

The paired accuracy difference (`3s_limit` minus `unrestricted`) was −1.87 percentage points (95% CI [−8.47, 5.12], Wilcoxon $p=0.625$); this study does not show evidence of an accuracy difference between conditions. The all-participant sensitivity analysis gives the same conclusion (difference −3.59 points, $p=0.352$). The paired median response-time difference was −1722.56 ms (95% CI [−2706.34, −851.06], $p=0.0004$). Do not interpret the non-significant accuracy test as proof of equivalence.

### Table 2. Latency of the Trial-Processing Function (µs) by Load Level

| Load (trials/batch) | N runs | Mean ± SD | Median (p25–p75) [95% CI] | p95 | p99 | Invalid sampled trials (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 30 | 1.10 ± 0.40 | 0.90 (0.80–1.50) [0.80; 1.25] | 1.70 | 1.84 | 0.0 |
| 2 | 30 | 2.02 ± 0.65 | 1.85 (1.70–2.20) [1.70; 2.05] | 2.83 | 4.31 | 0.0 |
| 5 | 30 | 3.35 ± 3.19 | 2.70 (2.60–2.90) [2.60; 2.80] | 3.91 | 15.43 | 0.0 |
| 10 | 30 | 4.00 ± 0.34 | 4.00 (3.80–4.18) [3.80; 4.10] | 4.41 | 5.00 | 0.3 |
| 20 | 30 | 7.77 ± 0.86 | 7.55 (7.30–8.10) [7.40; 7.90] | 8.77 | 10.60 | 0.0 |
| 50 | 30 | 20.98 ± 13.18 | 17.75 (15.25–20.18) [15.55; 20.05] | 47.86 | 68.77 | 0.1 |
| 100 | 30 | 32.21 ± 5.42 | 31.30 (30.13–31.90) [30.55; 31.80] | 39.71 | 53.22 | 0.2 |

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
| Processing pipeline (median, p95, p99, participant-clustered CIs, TIR guardrail) | `src/process_data.py` → `data/processed/*.csv` |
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