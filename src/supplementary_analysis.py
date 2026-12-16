"""Exposure-manipulation and post-hoc response-speed checks."""
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_config, resolve
from participant_level import (
    _cluster_ci,
    _permutation_mean_p,
)
from process_data import primary_analysis_trials, load_human_trials


def run_manipulation_checks(df: pd.DataFrame = None, cfg: dict = None, out_dir=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = df if df is not None else load_human_trials(cfg)
    if "participant_id" not in df.columns:
        result = pd.DataFrame([{
            "analysis": "skipped",
            "condition": "",
            "n_participants": 0,
            "n_trials": 0,
            "estimate": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_value": np.nan,
            "note": "participant_id is required for participant-level manipulation checks",
        }])
        if out_dir is not None:
            result.to_csv(Path(out_dir) / "manipulation_checks.csv", index=False)
            pd.DataFrame().to_csv(Path(out_dir) / "participant_timing_checks.csv", index=False)
        return result

    primary = primary_analysis_trials(df, cfg)
    limit_ms = float(cfg["experiment"]["viewing_time_limit_ms"])
    primary = primary.copy()
    primary["response_after_limit"] = primary["response_time_ms"] > limit_ms
    timing = primary.groupby(["participant_id", "condition"], as_index=False).agg(
        n_trials=("response_after_limit", "size"),
        n_responses_after_limit=("response_after_limit", "sum"),
    )
    timing["response_after_limit_pct"] = (
        100.0 * timing["n_responses_after_limit"] / timing["n_trials"]
    )

    rng = np.random.default_rng(cfg["experiment"]["random_seed"])
    n_boot = int(cfg["stats"]["bootstrap_iterations"])
    level = float(cfg["stats"]["ci_level"])
    rows = []
    for condition, group in timing.groupby("condition"):
        values = group["response_after_limit_pct"].to_numpy(dtype=float)
        lo, hi = _cluster_ci(values, n_boot, level, rng)
        rows.append({
            "analysis": "participant-mean response share after exposure limit",
            "condition": condition,
            "n_participants": len(values),
            "n_trials": int(group["n_trials"].sum()),
            "estimate": float(np.mean(values)),
            "ci_low": lo,
            "ci_high": hi,
            "p_value": np.nan,
            "note": "Denominator is all recorded trials; response time is decision latency, not face exposure.",
        })

    valid_unrestricted = primary[
        (primary["condition"] == "unrestricted") & primary["is_valid"]
    ].copy()
    valid_unrestricted["speed_group"] = np.where(
        valid_unrestricted["response_time_ms"] <= limit_ms, "fast_le_3s", "slow_gt_3s"
    )
    by_speed = valid_unrestricted.groupby(["participant_id", "speed_group"]).agg(
        n_trials=("is_correct", "size"),
        accuracy_pct=("is_correct", lambda values: 100.0 * values.mean()),
    )
    for speed_group in ("fast_le_3s", "slow_gt_3s"):
        if speed_group not in by_speed.index.get_level_values("speed_group"):
            continue
        values = by_speed.xs(speed_group, level="speed_group")["accuracy_pct"].to_numpy(dtype=float)
        lo, hi = _cluster_ci(values, n_boot, level, rng)
        trials_count = int(by_speed.xs(speed_group, level="speed_group")["n_trials"].sum())
        rows.append({
            "analysis": "post-hoc unrestricted accuracy by response speed",
            "condition": speed_group,
            "n_participants": len(values),
            "n_trials": trials_count,
            "estimate": float(np.mean(values)),
            "ci_low": lo,
            "ci_high": hi,
            "p_value": np.nan,
            "note": "Valid trials only; fast <= 3 s, slow > 3 s; exploratory and not causal.",
        })

    if not by_speed.empty:
        wide = by_speed["accuracy_pct"].unstack("speed_group")
        if {"fast_le_3s", "slow_gt_3s"} <= set(wide.columns):
            paired = wide[["fast_le_3s", "slow_gt_3s"]].dropna()
            differences = (paired["fast_le_3s"] - paired["slow_gt_3s"]).to_numpy(dtype=float)
            lo, hi = _cluster_ci(differences, n_boot, level, rng)
            rows.append({
                "analysis": "post-hoc paired unrestricted fast-minus-slow accuracy",
                "condition": "fast_le_3s - slow_gt_3s",
                "n_participants": len(differences),
                "n_trials": int(by_speed.loc[
                    by_speed.index.get_level_values("participant_id").isin(paired.index), "n_trials"
                ].sum()),
                "estimate": float(np.mean(differences)) if len(differences) else np.nan,
                "ci_low": lo,
                "ci_high": hi,
                "p_value": _permutation_mean_p(differences, rng),
                "note": "Post-hoc paired sign-flip permutation test; participant bootstrap CI; not causal.",
            })

    result = pd.DataFrame(rows).round(4)
    output = Path(out_dir) if out_dir else resolve(cfg["dataset"]["processed_dir"])
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "manipulation_checks.csv", index=False)
    timing.to_csv(output / "participant_timing_checks.csv", index=False)
    return result
