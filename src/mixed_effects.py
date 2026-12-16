"""Crossed participant/item logistic mixed-effects analysis."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import load_config, resolve
from process_data import primary_analysis_trials, load_human_trials


MODEL_FORMULA = (
    "is_correct ~ C(condition, Treatment(reference='unrestricted')) + C(is_ai) "
    "+ C(block_order) + C(device_type)"
)
VARIANCE_COMPONENTS = {
    "participant_intercept": "0 + C(participant_id)",
    "stimulus_intercept": "0 + C(stimulus_id)",
}


def _fit_sample(df: pd.DataFrame, sample: str, seed: int) -> list:
    required = {
        "participant_id", "stimulus_id", "condition", "is_ai",
        "block_order", "device_type", "is_correct",
    }
    missing = required - set(df.columns)
    if missing:
        return [{
            "sample": sample,
            "effect": "model",
            "term": "",
            "estimate": np.nan,
            "std_error": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "odds_ratio": np.nan,
            "p_value": np.nan,
            "n_participants": 0,
            "n_stimuli": 0,
            "n_trials": 0,
            "status": "skipped",
            "note": f"missing required columns: {', '.join(sorted(missing))}",
        }]
    valid = df[df["is_valid"]].dropna(subset=list(required)).copy()
    valid["is_correct"] = valid["is_correct"].astype(int)
    if valid["participant_id"].nunique() < 2 or valid["stimulus_id"].nunique() < 2:
        return [{
            "sample": sample,
            "effect": "model",
            "term": "",
            "estimate": np.nan,
            "std_error": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "odds_ratio": np.nan,
            "p_value": np.nan,
            "n_participants": int(valid["participant_id"].nunique()),
            "n_stimuli": int(valid["stimulus_id"].nunique()),
            "n_trials": len(valid),
            "status": "skipped",
            "note": "at least two participants and two stimuli are required",
        }]

    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    except ImportError as exc:
        raise ImportError(
            "Crossed mixed-effects analysis requires statsmodels; install dependencies from requirements.txt."
        ) from exc

    model = BinomialBayesMixedGLM.from_formula(MODEL_FORMULA, VARIANCE_COMPONENTS, valid)
    fitted = model.fit_vb(
        fit_method="BFGS",
        minim_opts={"maxiter": 5000, "gtol": 1e-5},
        rng=np.random.default_rng(seed),
    )
    if not fitted.optim_retvals.success:
        raise RuntimeError(
            f"Mixed-effects variational fit did not converge for {sample}: "
            f"{fitted.optim_retvals.message}"
        )
    base = {
        "sample": sample,
        "n_participants": int(valid["participant_id"].nunique()),
        "n_stimuli": int(valid["stimulus_id"].nunique()),
        "n_trials": len(valid),
        "status": "fit",
        "note": "Variational-Bayes binomial mixed model; random intercepts for participant and stimulus.",
    }
    rows = []
    for i, term in enumerate(model.exog_names):
        estimate = float(fitted.fe_mean[i])
        se = float(fitted.fe_sd[i])
        rows.append({
            **base,
            "effect": "fixed",
            "term": term,
            "estimate": estimate,
            "std_error": se,
            "ci_low": estimate - 1.96 * se,
            "ci_high": estimate + 1.96 * se,
            "odds_ratio": float(np.exp(estimate)),
            "p_value": (
                float(2.0 * stats.norm.sf(abs(estimate / se)))
                if se > 0 and term != "Intercept" else np.nan
            ),
        })
    for i, term in enumerate(model.vcp_names):
        log_sd = float(fitted.vcp_mean[i])
        log_sd_se = float(fitted.vcp_sd[i])
        rows.append({
            **base,
            "effect": "random_intercept_sd",
            "term": term,
            "estimate": float(np.exp(log_sd)),
            "std_error": log_sd_se,
            "ci_low": float(np.exp(log_sd - 1.96 * log_sd_se)),
            "ci_high": float(np.exp(log_sd + 1.96 * log_sd_se)),
            "odds_ratio": np.nan,
            "p_value": np.nan,
        })
    return rows


def run_mixed_effects(df: pd.DataFrame = None, cfg: dict = None, out_dir=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = df if df is not None else load_human_trials(cfg)
    primary = primary_analysis_trials(df, cfg)
    seed = int(cfg["experiment"]["random_seed"])
    rows = _fit_sample(primary, "primary", seed)

    if {"prior_exposure", "participant_id"} <= set(df.columns):
        prior = df.groupby("participant_id")["prior_exposure"].first()
        unsure_ids = set(prior[prior == "unsure"].index)
        if unsure_ids:
            no_unsure = primary[~primary["participant_id"].isin(unsure_ids)]
            rows.extend(_fit_sample(no_unsure, "sensitivity: exclude unsure", seed))

    result = pd.DataFrame(rows).round(6)
    output = Path(out_dir) if out_dir else resolve(cfg["dataset"]["processed_dir"])
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "mixed_effects.csv", index=False)

    if {"participant_id", "stimulus_id", "is_correct"} <= set(primary.columns):
        columns = ["is_correct"]
        if "is_ai" in primary:
            columns.append("is_ai")
        if "generator" in primary:
            columns.append("generator")
        item_accuracy = primary[primary["is_valid"]].groupby(
            ["stimulus_id", "condition"], as_index=False
        ).agg(
            n_trials=("is_correct", "size"),
            n_participants=("participant_id", "nunique"),
            accuracy_pct=("is_correct", lambda values: 100.0 * values.mean()),
            **{
                column: (column, "first")
                for column in columns[1:]
            },
        )
        item_accuracy.to_csv(output / "item_accuracy.csv", index=False)
    else:
        pd.DataFrame(columns=[
            "stimulus_id", "condition", "n_trials", "n_participants", "accuracy_pct",
        ]).to_csv(output / "item_accuracy.csv", index=False)
    return result
