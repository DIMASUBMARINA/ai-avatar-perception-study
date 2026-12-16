"""Participant-level analysis of the human trials (the primary analysis for real data).

Every participant answers in both conditions, so trials of one person are not independent.
Here each participant is one observation: accuracy / FPR / FNR / median RT are computed per participant and condition,
and conditions are compared with paired tests and a participant-level (cluster) bootstrap.

    python src/participant_level.py [--out DIR]

Output (data/processed/): participant_table.csv, participant_level_tests.csv
Exploratory metrics (everything except accuracy) are not corrected for multiple comparisons.

participant_level_tests.csv has a `sample` column:
  primary                       participants without the excluded prior_exposure answers (config participants.exclude_prior_exposure)
  sensitivity: all participants the same tests on everybody, to see whether the exclusion changes the conclusions
  check: all participants       leakage check: accuracy vs. the order in which participants finished (Spearman, first vs second half);
                                a rise over time suggests that answers were passed on
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from common import load_config, resolve, trials_path
from process_data import calculate_criterion_c, calculate_d_prime, load_human_trials

A, B = "3s_limit", "unrestricted"
PAIRED_METRICS = [
    "accuracy_pct", "fpr_pct", "fnr_pct", "d_prime", "criterion_c",
    "median_rt_ms", "accuracy_all_pct",
]
MIN_PAIRS = 6   # fewer participants than this: no p-value is reported (Wilcoxon would be meaningless)
N_PERMUTATIONS = 100_000


def participant_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per participant x condition. *_pct metrics use valid trials; accuracy_all_pct uses all trials (sensitivity)."""
    rows = []
    for (pid, cond), g in df.groupby(["participant_id", "condition"]):
        v = g[g["is_valid"]]
        neg, pos = v[v["is_ai"] == 0], v[v["is_ai"] == 1]
        hits = int((pos["user_choice"] == 1).sum())
        false_alarms = int((neg["user_choice"] == 1).sum())
        rows.append({
            "participant_id": pid, "condition": cond, "n_trials": len(g), "n_valid": len(v),
            "invalid_trial_rate_pct": 100.0 * (1 - len(v) / len(g)),
            "accuracy_pct": 100.0 * v["is_correct"].mean() if len(v) else np.nan,
            "fpr_pct": 100.0 * (neg["user_choice"] == 1).mean() if len(neg) else np.nan,
            "fnr_pct": 100.0 * (pos["user_choice"] == 0).mean() if len(pos) else np.nan,
            "d_prime": calculate_d_prime(
                hits / len(pos) if len(pos) else 0.0,
                false_alarms / len(neg) if len(neg) else 0.0,
                len(pos), len(neg),
            ),
            "criterion_c": calculate_criterion_c(
                hits / len(pos) if len(pos) else 0.0,
                false_alarms / len(neg) if len(neg) else 0.0,
                len(pos), len(neg),
            ),
            "mean_rt_ms": v["response_time_ms"].mean() if len(v) else np.nan,
            "median_rt_ms": v["response_time_ms"].median() if len(v) else np.nan,
            "accuracy_all_pct": 100.0 * g["is_correct"].mean(),
        })
    return pd.DataFrame(rows).round(3)


def _wilcoxon_details(x: np.ndarray) -> dict:
    """Wilcoxon signed-rank details, explicitly excluding zero differences."""
    x = x[~np.isnan(x)]
    if len(x) < MIN_PAIRS:
        return {
            "wilcoxon_w": np.nan, "wilcoxon_p": np.nan,
            "nonzero_pairs": int(np.count_nonzero(x)), "zero_pairs": int(np.count_nonzero(x == 0)),
            "tied_nonzero_pairs": 0, "rank_biserial": np.nan,
            "wilcoxon_note": f"fewer than {MIN_PAIRS} participants, no test",
        }
    nonzero = x[x != 0]
    if not len(nonzero):
        return {
            "wilcoxon_w": np.nan, "wilcoxon_p": np.nan, "nonzero_pairs": 0,
            "zero_pairs": len(x), "tied_nonzero_pairs": 0, "rank_biserial": np.nan,
            "wilcoxon_note": "all differences are zero",
        }
    abs_values = np.abs(nonzero)
    _, counts = np.unique(abs_values, return_counts=True)
    tied = int(np.sum(counts[counts > 1]))
    ranks = stats.rankdata(abs_values)
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    res = stats.wilcoxon(nonzero, zero_method="wilcox", correction=False, alternative="two-sided", method="auto")
    total = positive + negative
    return {
        "wilcoxon_w": float(res.statistic),
        "wilcoxon_p": float(res.pvalue),
        "nonzero_pairs": len(nonzero),
        "zero_pairs": int(np.count_nonzero(x == 0)),
        "tied_nonzero_pairs": tied,
        "rank_biserial": (positive - negative) / total if total else np.nan,
        "wilcoxon_note": "SciPy method=auto; zeros omitted; tied absolute differences use average ranks; two-sided",
    }


def _permutation_mean_p(x: np.ndarray, rng, n_permutations: int = N_PERMUTATIONS) -> float:
    """Two-sided paired sign-flip permutation test of the arithmetic mean difference."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < MIN_PAIRS:
        return np.nan
    observed = abs(float(np.mean(x)))
    if len(x) <= 16:
        ids = np.arange(1 << len(x), dtype=np.uint32)[:, None]
        bits = np.arange(len(x), dtype=np.uint32)
        signs = 1.0 - 2.0 * ((ids >> bits) & 1)
        permuted = np.abs(np.mean(signs * x, axis=1))
        return float(np.mean(permuted >= observed - 1e-12))
    exceed = 0
    done = 0
    while done < n_permutations:
        size = min(10_000, n_permutations - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, len(x)))
        permuted = np.abs(np.mean(signs * x, axis=1))
        exceed += int(np.count_nonzero(permuted >= observed - 1e-12))
        done += size
    return (exceed + 1) / (n_permutations + 1)


def _power_sensitivity(differences: np.ndarray, alpha: float = 0.05, target_power: float = 0.80) -> float:
    """Smallest detectable mean difference for a paired t test using observed SD."""
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    n = len(differences)
    if n < 2:
        return np.nan
    sd = float(np.std(differences, ddof=1))
    if sd == 0:
        return 0.0
    df = n - 1
    critical = stats.t.ppf(1.0 - alpha / 2.0, df)

    def achieved_power(effect: float) -> float:
        ncp = effect * np.sqrt(n) / sd
        return float(stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp))

    upper = sd
    while achieved_power(upper) < target_power and upper < 8.0 * sd:
        upper *= 2.0
    detectable = brentq(lambda effect: achieved_power(effect) - target_power, 0.0, upper)
    return float(detectable)


def _cluster_ci(values: np.ndarray, n_boot: int, level: float, rng) -> tuple:
    """Bootstrap CI of the mean over participants (rows of `values` are resampled together)."""
    n = len(values)
    if n < 2:
        return np.nan, np.nan
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.nanmean(values[idx], axis=1)
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    return float(np.percentile(means, lo)), float(np.percentile(means, hi))


def participant_tests(table: pd.DataFrame, cfg: dict, rng, a: str = A, b: str = B) -> pd.DataFrame:
    n_boot, level = cfg["stats"]["bootstrap_iterations"], cfg["stats"]["ci_level"]
    rows = []
    for metric in PAIRED_METRICS:
        wide = table.pivot(index="participant_id", columns="condition", values=metric)
        if a not in wide or b not in wide:
            continue
        # per-condition means over participants
        for cond in (a, b):
            col = wide[cond].dropna().to_numpy()
            lo, hi = _cluster_ci(col, n_boot, level, rng)
            rows.append({"analysis": "condition mean over participants", "metric": metric, "condition": cond,
                         "n": len(col), "estimate": col.mean() if len(col) else np.nan, "ci_low": lo, "ci_high": hi,
                         "statistic": np.nan, "p_value": np.nan, "note": ""})
        # paired difference A - B
        pair = wide[[a, b]].dropna()
        diff = (pair[a] - pair[b]).to_numpy()
        wilcoxon = _wilcoxon_details(diff)
        permutation_p = _permutation_mean_p(diff, rng)
        lo, hi = _cluster_ci(diff, n_boot, level, rng)
        inference_note = (
            f"fewer than {MIN_PAIRS} paired participants; no permutation or Wilcoxon p-value."
            if len(diff) < MIN_PAIRS else
            "Percentile bootstrap CI for mean difference; permutation test targets the same mean. "
            "Wilcoxon results are supplementary."
        )
        rows.append({"analysis": f"paired difference {a} - {b}", "metric": metric, "condition": "",
                     "n": len(diff), "estimate": diff.mean() if len(diff) else np.nan, "ci_low": lo, "ci_high": hi,
                     "statistic": float(np.mean(diff)) if len(diff) else np.nan,
                     "p_value": permutation_p, "test": "paired sign-flip permutation test for mean",
                     **wilcoxon,
                     "note": inference_note})
        if metric == "accuracy_pct":
            margin = float(cfg["stats"].get("equivalence_margin_pct_points", 5.0))
            equivalence_alpha = float(cfg["stats"].get("equivalence_alpha", 0.05))
            if len(diff) >= 2:
                sd = float(np.std(diff, ddof=1))
                se = sd / np.sqrt(len(diff))
                t_critical = stats.t.ppf(1.0 - equivalence_alpha, len(diff) - 1)
                eq_low, eq_high = (float(np.mean(diff) - t_critical * se),
                                   float(np.mean(diff) + t_critical * se))
                eq_status = "supported" if eq_low > -margin and eq_high < margin else "not established"
                mde = _power_sensitivity(diff)
            else:
                eq_low = eq_high = mde = np.nan
                eq_status = "not evaluated: fewer than 2 paired participants"
            rows.append({
                "analysis": "accuracy sensitivity power and 90% CI equivalence check",
                "metric": metric, "condition": "", "n": len(diff),
                "estimate": float(np.mean(diff)) if len(diff) else np.nan,
                "ci_low": eq_low, "ci_high": eq_high, "statistic": np.nan, "p_value": np.nan,
                "test": f"paired t sensitivity calculation; two one-sided {equivalence_alpha:.0%} CI criterion",
                "equivalence_margin_pct_points": margin,
                "minimum_detectable_effect_pct_points_80_power": mde,
                "note": f"90% paired t CI; equivalence {eq_status}. MDE is post-hoc using observed SD, "
                        "not an a priori sample-size justification.",
            })
    # accuracy against chance (50%) in each condition
    wide = table.pivot(index="participant_id", columns="condition", values="accuracy_pct")
    for cond in (a, b):
        if cond not in wide:
            continue
        col = wide[cond].dropna().to_numpy()
        differences = col - 50.0
        wilcoxon = _wilcoxon_details(differences)
        p = _permutation_mean_p(differences, rng)
        rows.append({"analysis": "accuracy mean vs 50% chance (sign-flip permutation)", "metric": "accuracy_pct", "condition": cond,
                     "n": len(col), "estimate": col.mean() if len(col) else np.nan, "ci_low": np.nan, "ci_high": np.nan,
                     "statistic": float(np.mean(differences)) if len(differences) else np.nan,
                     "p_value": p, "test": "one-sample sign-flip permutation test for mean difference from 50%",
                     **wilcoxon,
                     "note": (
                         f"fewer than {MIN_PAIRS} participants; no permutation or Wilcoxon p-value."
                         if len(col) < MIN_PAIRS else
                         "Wilcoxon signed-rank on differences from chance reported as supplementary detail."
                     )})

    if a in table["condition"].unique() and b in table["condition"].unique():
        error_rates = table.pivot(index="participant_id", columns="condition", values=["fpr_pct", "fnr_pct"])
        if all((metric, condition) in error_rates.columns for metric in ("fpr_pct", "fnr_pct") for condition in (a, b)):
            paired = error_rates[[("fpr_pct", a), ("fnr_pct", a), ("fpr_pct", b), ("fnr_pct", b)]].dropna()
            contrast = ((paired[("fpr_pct", a)] - paired[("fnr_pct", a)]) -
                        (paired[("fpr_pct", b)] - paired[("fnr_pct", b)])).to_numpy()
            wilcoxon = _wilcoxon_details(contrast)
            lo, hi = _cluster_ci(contrast, n_boot, level, rng)
            rows.append({
                "analysis": f"RQ2 error-asymmetry interaction ({a} - {b})",
                "metric": "error_asymmetry_interaction_pp", "condition": "", "n": len(contrast),
                "estimate": float(np.mean(contrast)) if len(contrast) else np.nan,
                "ci_low": lo, "ci_high": hi,
                "statistic": float(np.mean(contrast)) if len(contrast) else np.nan,
                "p_value": _permutation_mean_p(contrast, rng),
                "test": "paired sign-flip permutation test for mean difference-in-differences",
                **wilcoxon,
                "note": "Positive values indicate a larger FPR-minus-FNR asymmetry in the 3 s condition; "
                        "percentile bootstrap CI resamples participants.",
            })
    return pd.DataFrame(rows).round(4)


def participant_info(df: pd.DataFrame) -> pd.DataFrame:
    """Per participant: prior_exposure answer and the rank of the finishing time (1 = first to finish), when available."""
    g = df.groupby("participant_id")
    out = pd.DataFrame(index=g.size().index)
    if "prior_exposure" in df.columns:
        out["prior_exposure"] = g["prior_exposure"].first()
    if "submitted_at" in df.columns:
        when = pd.to_datetime(g["submitted_at"].min(), utc=True, errors="coerce")
        out["submit_rank"] = when.rank(method="first").astype("Int64")
    return out.reset_index()


def excluded_participants(df: pd.DataFrame, cfg: dict) -> set:
    values = set((cfg.get("participants") or {}).get("exclude_prior_exposure") or [])
    if not values or "prior_exposure" not in df.columns:
        return set()
    first = df.groupby("participant_id")["prior_exposure"].first()
    return set(first[first.isin(values)].index)


def leakage_checks(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Does accuracy drift with the order of finishing? (all participants, both conditions, valid trials)"""
    if "submitted_at" not in df.columns:
        return pd.DataFrame()
    min_n = (cfg.get("participants") or {}).get("min_participants_order_check", 8)
    acc = df[df["is_valid"]].groupby("participant_id")["is_correct"].mean() * 100
    when = pd.to_datetime(df.groupby("participant_id")["submitted_at"].min(), utc=True, errors="coerce")
    d = pd.DataFrame({"acc": acc, "when": when}).dropna().sort_values("when", kind="stable")
    n = len(d)
    base = {"metric": "accuracy_pct", "condition": "", "n": n, "ci_low": np.nan, "ci_high": np.nan}
    rows = []
    if n < min_n:
        note = f"fewer than {min_n} participants, no check"
        rows.append({**base, "analysis": "accuracy vs order of finishing (Spearman rho)", "estimate": np.nan,
                     "statistic": np.nan, "p_value": np.nan, "note": note})
        rows.append({**base, "analysis": "accuracy second half - first half (Mann-Whitney)", "estimate": np.nan,
                     "statistic": np.nan, "p_value": np.nan, "note": note})
        return pd.DataFrame(rows).round(4)
    if d["acc"].nunique() < 2:
        rho, p, note = np.nan, np.nan, "accuracy is identical for all participants"
    else:
        res = stats.spearmanr(np.arange(n), d["acc"].to_numpy())
        rho, p, note = float(res.statistic), float(res.pvalue), ""
    rows.append({**base, "analysis": "accuracy vs order of finishing (Spearman rho)", "estimate": rho,
                 "statistic": np.nan, "p_value": p, "note": note})
    first, second = d["acc"].iloc[: n // 2], d["acc"].iloc[n - n // 2:]
    mw = stats.mannwhitneyu(second, first, alternative="two-sided")
    rows.append({**base, "n": f"{len(first)}+{len(second)}", "analysis": "accuracy second half - first half (Mann-Whitney)",
                 "estimate": float(second.mean() - first.mean()), "statistic": float(mw.statistic),
                 "p_value": float(mw.pvalue), "note": ""})
    return pd.DataFrame(rows).round(4)


def run(cfg: dict = None, out_dir=None) -> tuple:
    cfg = cfg or load_config()
    df = load_human_trials(cfg)
    table = participant_table(df).merge(participant_info(df), on="participant_id", how="left")
    excluded = excluded_participants(df, cfg)
    table["in_primary"] = ~table["participant_id"].isin(excluded)
    seed = cfg["experiment"]["random_seed"]
    parts = [participant_tests(table[table["in_primary"]], cfg, np.random.default_rng(seed)).assign(sample="primary")]
    if excluded:
        parts.append(participant_tests(table, cfg, np.random.default_rng(seed)).assign(sample="sensitivity: all participants"))
    if "prior_exposure" in table.columns:
        no_unsure = table[table["in_primary"] & table["prior_exposure"].ne("unsure")]
        if no_unsure["participant_id"].nunique() < table[table["in_primary"]]["participant_id"].nunique():
            parts.append(participant_tests(no_unsure, cfg, np.random.default_rng(seed)).assign(
                sample="sensitivity: exclude unsure"
            ))
    leak = leakage_checks(df, cfg)
    if len(leak):
        parts.append(leak.assign(sample="check: all participants"))
    tests = pd.concat(parts, ignore_index=True)
    tests = tests[["sample"] + [c for c in tests.columns if c != "sample"]]
    out = Path(out_dir) if out_dir else resolve(cfg["dataset"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "participant_table.csv", index=False)
    tests.to_csv(out / "participant_level_tests.csv", index=False)
    return table, tests, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="output directory (default: dataset.processed_dir)")
    args = ap.parse_args()
    cfg = load_config()
    print(f"[PARTICIPANT LEVEL] reading {trials_path(cfg)}")
    table, tests, out = run(cfg, args.out)
    print(f"participants: {table['participant_id'].nunique()}  in primary analysis: {int(table['in_primary'].sum())}")
    print(tests.to_string(index=False))
    print(f"[EXPORT] participant_table.csv, participant_level_tests.csv -> {out}")
