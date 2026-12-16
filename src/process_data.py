"""Data processing: schema check, warm-up filter, aggregation, bootstrap CIs, and guardrails.

Writes processed benchmark and human-trial summaries to data/processed/.
"""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from common import ROOT, load_config, resolve, trial_flags, trials_path

REQUIRED_LOG_COLUMNS = {
    "phase", "run_id", "load_level", "batch_latency_us", "n_invalid", "error_rate_pct", "runtime_error",
}


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_ci(arrays: tuple, stat_fn, n_boot: int, level: float, rng) -> tuple:
    """Percentile-bootstrap CI. `arrays` are resampled jointly; `stat_fn` maps (n_boot, n) -> (n_boot,)."""
    n = len(arrays[0])
    if n == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = stat_fn(*[np.asarray(a)[idx] for a in arrays])
    alpha = (100.0 - level) / 2.0
    lo, hi = np.nanpercentile(samples, [alpha, 100.0 - alpha])
    return float(lo), float(hi)


def _median(x): return np.median(x, axis=1)
def _p(q): return lambda x: np.percentile(x, q, axis=1)


def primary_analysis_trials(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Apply the preregistered prior-exposure exclusion at participant level."""
    excluded_values = set((cfg.get("participants") or {}).get("exclude_prior_exposure") or [])
    if not excluded_values or "prior_exposure" not in df.columns or "participant_id" not in df.columns:
        return df.copy()
    exposure = df.groupby("participant_id")["prior_exposure"].first()
    excluded_ids = exposure[exposure.isin(excluded_values)].index
    return df[~df["participant_id"].isin(excluded_ids)].copy()


def _condition_metrics(g: pd.DataFrame) -> dict:
    valid = g[g["is_valid"]]
    ai = valid["is_ai"].to_numpy()
    choice = valid["user_choice"].to_numpy()
    rt = valid["response_time_ms"].to_numpy()
    tp = int(((ai == 1) & (choice == 1)).sum())
    tn = int(((ai == 0) & (choice == 0)).sum())
    fp = int(((ai == 0) & (choice == 1)).sum())
    fn = int(((ai == 1) & (choice == 0)).sum())
    n_valid = len(valid)
    n_ai, n_real = tp + fn, fp + tn
    hit_rate = tp / n_ai if n_ai else 0.0
    false_alarm_rate = fp / n_real if n_real else 0.0
    return {
        "accuracy_pct": 100.0 * (tp + tn) / n_valid if n_valid else np.nan,
        "fpr_pct": 100.0 * fp / n_real if n_real else np.nan,
        "fnr_pct": 100.0 * fn / n_ai if n_ai else np.nan,
        "mean_rt_ms": float(np.mean(rt)) if n_valid else np.nan,
        "median_rt_ms": float(np.median(rt)) if n_valid else np.nan,
        "d_prime": calculate_d_prime(hit_rate, false_alarm_rate, n_ai, n_real),
        "criterion_c": calculate_criterion_c(hit_rate, false_alarm_rate, n_ai, n_real),
        "invalid_trial_rate_pct": 100.0 * (len(g) - n_valid) / len(g) if len(g) else np.nan,
    }


def _cluster_bootstrap_cis(g: pd.DataFrame, cfg: dict, rng) -> dict:
    """Bootstrap participant-level metric means by resampling whole participants."""
    if "participant_id" in g.columns:
        groups = [participant for _, participant in g.groupby("participant_id", sort=False)]
    else:
        groups = [g.iloc[[index]] for index in range(len(g))]
    if len(groups) < 2:
        return {}
    values = pd.DataFrame([_condition_metrics(group) for group in groups])
    n_boot = cfg["stats"]["bootstrap_iterations"]
    level = cfg["stats"]["ci_level"]
    metric_names = ("accuracy_pct", "fpr_pct", "fnr_pct", "mean_rt_ms", "median_rt_ms", "d_prime", "criterion_c")
    draws = {name: [] for name in metric_names}
    for selected in rng.integers(0, len(groups), size=(n_boot, len(groups))):
        sample = values.iloc[selected]
        for name in metric_names:
            draws[name].append(sample[name].mean())
    alpha = (100.0 - level) / 2.0
    intervals = {}
    for name, values in draws.items():
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            low, high = np.percentile(finite, [alpha, 100.0 - alpha])
            intervals[name] = (float(low), float(high))
    return intervals


def calculate_d_prime(hit_rate: float, fa_rate: float, n_signal: int, n_noise: int) -> float:
    """Sensitivity index d' with Hautus log-linear correction: (k + 0.5) / (n + 1)."""
    adjusted_hr = (hit_rate * n_signal + 0.5) / (n_signal + 1.0)
    adjusted_far = (fa_rate * n_noise + 0.5) / (n_noise + 1.0)
    return float(norm.ppf(adjusted_hr) - norm.ppf(adjusted_far))


def calculate_criterion_c(hit_rate: float, fa_rate: float, n_signal: int, n_noise: int) -> float:
    """Signal-detection response criterion with the same Hautus correction as d-prime."""
    adjusted_hr = (hit_rate * n_signal + 0.5) / (n_signal + 1.0)
    adjusted_far = (fa_rate * n_noise + 0.5) / (n_noise + 1.0)
    return float(-0.5 * (norm.ppf(adjusted_hr) + norm.ppf(adjusted_far)))


def iqr_outlier_flag(values: pd.Series, factor: float) -> pd.Series:
    """Flag IQR outliers without removing them."""
    q25, q75 = values.quantile(0.25), values.quantile(0.75)
    iqr = q75 - q25
    return (values < q25 - factor * iqr) | (values > q75 + factor * iqr)


# ----------------------------------------------------------------------------- part 1: system latency
def load_benchmark_log(path=None) -> pd.DataFrame:
    """Load the raw JSONL log and validate its schema."""
    path = path or resolve(load_config()["dataset"]["jsonl_output_path"])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python src/benchmark.py` first.")
    df = pd.read_json(path, lines=True)
    missing = REQUIRED_LOG_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Raw log is missing required columns: {sorted(missing)}")
    bad = set(df["phase"].unique()) - {"warmup", "benchmark"}
    if bad:
        raise ValueError(f"Unknown phase values: {sorted(bad)}")
    return df


def filter_warmup(df: pd.DataFrame) -> pd.DataFrame:
    """Drop warm-up runs, keep phase == 'benchmark'."""
    return df[df["phase"] == "benchmark"].copy()


def aggregate_latency(df_bench: pd.DataFrame, cfg: dict, rng) -> pd.DataFrame:
    n_boot = cfg["stats"]["bootstrap_iterations"]
    level = cfg["stats"]["ci_level"]
    factor = cfg["stats"]["iqr_factor"]
    rows = []
    for load, g in df_bench.groupby("load_level"):
        y = g["batch_latency_us"].to_numpy()
        row = {
            "load_level": int(load),
            "n_runs": len(y),
            "mean_us": y.mean(),
            "sd_us": y.std(ddof=1),
            "p25_us": np.percentile(y, 25),
            "p50_us": np.percentile(y, 50),
            "p75_us": np.percentile(y, 75),
            "p95_us": np.percentile(y, 95),
            "p99_us": np.percentile(y, 99),
        }
        for name, fn in (("p50", _median), ("p95", _p(95)), ("p99", _p(99))):
            lo, hi = bootstrap_ci((y,), fn, n_boot, level, rng)
            row[f"{name}_ci95_low_us"], row[f"{name}_ci95_high_us"] = lo, hi
        row["n_iqr_outliers"] = int(iqr_outlier_flag(g["batch_latency_us"], factor).sum())
        row["error_rate_pct"] = 100.0 * g["n_invalid"].sum() / g["load_level"].sum()
        row["runtime_errors"] = int(g["runtime_error"].sum())
        row["guardrail_ok"] = bool(
            row["error_rate_pct"] <= cfg["guardrails"]["max_allowed_invalid_trial_percent"]
        )
        rows.append(row)
    return pd.DataFrame(rows).round(3)


# ----------------------------------------------------------------------------- part 2: human perception
def load_human_trials(cfg: dict = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = pd.read_csv(trials_path(cfg))
    flags = trial_flags(df, cfg)
    df = pd.concat([df, flags], axis=1)
    df["is_valid"] = ~flags.any(axis=1)
    df["is_correct"] = (df["is_ai"] == df["user_choice"])
    df["is_iqr_outlier"] = False
    for _, idx in df.groupby("condition").groups.items():
        df.loc[idx, "is_iqr_outlier"] = iqr_outlier_flag(df.loc[idx, "response_time_ms"], cfg["stats"]["iqr_factor"])
    return df


def aggregate_human(df: pd.DataFrame, cfg: dict, rng) -> pd.DataFrame:
    """Summarize the primary human sample with participant-clustered confidence intervals."""
    participant_results = None
    if "participant_id" in df.columns:
        from participant_level import participant_table, participant_tests

        participant_results = participant_tests(
            participant_table(df),
            cfg,
            np.random.default_rng(cfg["experiment"]["random_seed"]),
        )
    rows = []
    for cond, g in df.groupby("condition"):
        n_total = len(g)
        if "participant_id" in g.columns:
            clusters = [participant for _, participant in g.groupby("participant_id", sort=False)]
        else:
            clusters = [g.iloc[[index]] for index in range(len(g))]
        participant_values = pd.DataFrame([_condition_metrics(participant) for participant in clusters])
        values = participant_values.mean(numeric_only=True).to_dict()
        v = g[g["is_valid"]]
        rt = v["response_time_ms"].to_numpy()
        row = {
            "condition": cond, "n_total": n_total, "sample_size": len(v),
            "n_participants": int(g["participant_id"].nunique()) if "participant_id" in g else np.nan,
            **values,
            "invalid_trial_rate_pct": 100.0 * (~g["is_valid"]).sum() / n_total,
            "std_rt_ms": rt.std(ddof=1) if len(rt) > 1 else np.nan,
            "p25_rt_ms": np.percentile(rt, 25), "median_p50_ms": np.percentile(rt, 50),
            "p75_rt_ms": np.percentile(rt, 75), "p95_rt_ms": np.percentile(rt, 95),
            "p99_rt_ms": np.percentile(rt, 99),
            "n_iqr_outliers": int(v["is_iqr_outlier"].sum()),
        }
        for name, (lo, hi) in _cluster_bootstrap_cis(g, cfg, rng).items():
            row[f"{name}_ci95_low"], row[f"{name}_ci95_high"] = lo, hi
        if participant_results is not None:
            condition_means = participant_results[
                (participant_results["analysis"] == "condition mean over participants")
                & (participant_results["condition"] == cond)
            ].set_index("metric")
            for name in ("accuracy_pct", "fpr_pct", "fnr_pct", "d_prime", "criterion_c", "median_rt_ms"):
                if name in condition_means.index:
                    metric = condition_means.loc[name]
                    row[name] = metric["estimate"]
                    row[f"{name}_ci95_low"] = metric["ci_low"]
                    row[f"{name}_ci95_high"] = metric["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def run_statistical_tests(
    df: pd.DataFrame, a: str = "3s_limit", b: str = "unrestricted", cfg: dict = None
) -> pd.DataFrame:
    """Compare repeated-measures conditions using participant-paired tests."""
    from participant_level import participant_table, participant_tests

    cfg = cfg or load_config()
    df = primary_analysis_trials(df, cfg)
    if "participant_id" not in df.columns:
        return pd.DataFrame(columns=["analysis", "metric", "condition", "n", "estimate", "ci_low", "ci_high",
                                     "statistic", "p_value", "note"])
    table = participant_table(df)
    table = table[table["condition"].isin((a, b))]
    results = participant_tests(table, cfg, np.random.default_rng(cfg["experiment"]["random_seed"]), a, b)
    return results[results["analysis"].str.startswith("paired difference")].reset_index(drop=True)


# ----------------------------------------------------------------------------- orchestration
def process_and_aggregate(input_path=None, output_dir=None) -> dict:
    """Run the full processing pass; the fixed rng call order makes results reproducible."""
    from pathlib import Path
    cfg = load_config()
    out = Path(output_dir) if output_dir else resolve(cfg["dataset"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["experiment"]["random_seed"])

    print("[STEP 1] Loading raw JSONL log, validating schema, discarding warm-up runs")
    raw = load_benchmark_log(Path(input_path) if input_path else None)
    bench = filter_warmup(raw)
    print(f"         raw={len(raw)}  warmup dropped={len(raw) - len(bench)}  kept={len(bench)}")

    print("[STEP 2] Aggregating system latency (p50/p95/p99 + bootstrap 95% CI)")
    latency = aggregate_latency(bench, cfg, rng)

    print(f"[STEP 3] Aggregating primary human sample from {trials_path(cfg)}")
    all_trials = load_human_trials(cfg)
    trials = primary_analysis_trials(all_trials, cfg)
    metrics = aggregate_human(trials, cfg, rng)
    if "participant_id" in all_trials.columns:
        from participant_level import run as run_participant_analysis
        _, participant_results, _ = run_participant_analysis(cfg, out)
        primary_means = participant_results[
            (participant_results["sample"] == "primary")
            & (participant_results["analysis"] == "condition mean over participants")
        ]
        for metric, source_metric in (
            ("accuracy_pct", "accuracy_pct"),
            ("fpr_pct", "fpr_pct"),
            ("fnr_pct", "fnr_pct"),
            ("d_prime", "d_prime"),
            ("criterion_c", "criterion_c"),
            ("median_rt_ms", "median_rt_ms"),
        ):
            for result in primary_means[primary_means["metric"] == source_metric].itertuples(index=False):
                row_index = metrics.index[metrics["condition"] == result.condition]
                if len(row_index):
                    metrics.loc[row_index, metric] = result.estimate
                    metrics.loc[row_index, f"{metric}_ci95_low"] = result.ci_low
                    metrics.loc[row_index, f"{metric}_ci95_high"] = result.ci_high
    else:
        participant_results = pd.DataFrame()
        pd.DataFrame().to_csv(out / "participant_table.csv", index=False)
        pd.DataFrame().to_csv(out / "participant_level_tests.csv", index=False)
    tests = run_statistical_tests(trials, cfg=cfg)

    from supplementary_analysis import run_manipulation_checks
    manipulation_checks = run_manipulation_checks(all_trials, cfg, out)
    from mixed_effects import run_mixed_effects
    mixed_effects = run_mixed_effects(all_trials, cfg, out)

    metrics.to_csv(out / "metrics_summary.csv", index=False)
    latency.to_csv(out / "latency_by_load.csv", index=False)
    tests.to_csv(out / "statistical_tests.csv", index=False)
    human_path = trials_path(cfg)
    digest = hashlib.sha256(human_path.read_bytes()).hexdigest()
    summary = {}
    for row in metrics.to_dict(orient="records"):
        summary[row["condition"]] = {
            "participant_count": int(row["n_participants"]),
            "trial_count": int(row["n_total"]),
            "valid_trial_count": int(row["sample_size"]),
            "accuracy_percent": row["accuracy_pct"],
            "fpr_percent": row["fpr_pct"],
            "fnr_percent": row["fnr_pct"],
            "d_prime": row["d_prime"],
            "criterion_c": row["criterion_c"],
            "latency_metrics_ms": {
                "mean_of_participant_means": row["mean_rt_ms"],
                "mean_of_participant_medians": row["median_rt_ms"],
                "trial_level_percentiles": {
                    "p50": row["median_p50_ms"],
                    "p95": row["p95_rt_ms"],
                    "p99": row["p99_rt_ms"],
                },
            },
            "invalid_trial_rate_percent": row["invalid_trial_rate_pct"],
        }
    with open(out / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset": {
                "path": human_path.relative_to(ROOT).as_posix() if human_path.is_relative_to(ROOT) else human_path.as_posix(),
                "sha256": digest,
                "all_participants": int(all_trials["participant_id"].nunique()) if "participant_id" in all_trials else None,
                "primary_participants": int(trials["participant_id"].nunique()) if "participant_id" in trials else None,
                "excluded_prior_exposure": (cfg.get("participants") or {}).get("exclude_prior_exposure", []),
            },
            "summary": summary,
        }, f, indent=2, ensure_ascii=False)
    print(f"[EXPORT] metrics_summary.csv, metrics_summary.json, latency_by_load.csv, "
          f"statistical_tests.csv, participant-level outputs -> {out}")
    return {
        "metrics": metrics, "latency": latency, "tests": tests,
        "participant_tests": participant_results, "manipulation_checks": manipulation_checks,
        "mixed_effects": mixed_effects,
    }


if __name__ == "__main__":
    res = process_and_aggregate()
    for name in ("metrics", "latency", "tests", "participant_tests"):
        frame = res[name]
        print(f"\n--- {name} ---")
        if name == "metrics":
            cols = [
                "condition", "n_participants", "accuracy_pct", "fpr_pct", "fnr_pct",
                "d_prime", "criterion_c", "invalid_trial_rate_pct",
            ]
            frame = frame[[column for column in cols if column in frame]]
        elif name == "participant_tests":
            relevant = (
                frame["analysis"].str.startswith("paired difference")
                | frame["analysis"].str.startswith("RQ2")
                | frame["analysis"].str.contains("sensitivity power")
            )
            cols = [
                "sample", "analysis", "metric", "n", "estimate", "ci_low", "ci_high",
                "p_value", "rank_biserial",
            ]
            frame = frame.loc[relevant, [column for column in cols if column in frame]]
        print(frame.to_string(index=False))
    for name in ("manipulation_checks", "mixed_effects"):
        print(f"\n--- {name}: {len(res[name])} output rows ---")
        if not res[name].empty:
            cols = [c for c in ("analysis", "sample", "effect", "term", "estimate", "p_value", "status") if c in res[name]]
            print(res[name][cols].to_string(index=False))
