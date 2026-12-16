import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIXTURE = ROOT / "tests" / "fixtures" / "web_export_sample.csv"


def test_manipulation_checks_report_exposure_share_and_posthoc_speed(tmp_path, monkeypatch):
    import supplementary_analysis as sa
    from common import load_config
    from process_data import load_human_trials

    monkeypatch.delenv("AVATAR_TRIALS_PATH", raising=False)
    cfg = load_config()
    cfg["dataset"]["human_trials_path"] = str(FIXTURE)
    results = sa.run_manipulation_checks(load_human_trials(cfg), cfg, tmp_path)
    checks = results.set_index(["analysis", "condition"])
    assert checks.loc[("participant-mean response share after exposure limit", "3s_limit"), "estimate"] > 0
    assert ("post-hoc unrestricted accuracy by response speed", "fast_le_3s") in checks.index
    assert ("post-hoc paired unrestricted fast-minus-slow accuracy", "fast_le_3s - slow_gt_3s") in checks.index
    timing = __import__("pandas").read_csv(tmp_path / "participant_timing_checks.csv")
    assert {"participant_id", "condition", "response_after_limit_pct"} <= set(timing.columns)


def test_crossed_mixed_model_and_item_accuracy_are_exported(tmp_path, monkeypatch):
    import mixed_effects as me
    from common import load_config
    from process_data import load_human_trials
    import pandas as pd

    monkeypatch.delenv("AVATAR_TRIALS_PATH", raising=False)
    cfg = load_config()
    df = load_human_trials(cfg)
    results = me.run_mixed_effects(df, cfg, tmp_path)
    primary = results[results["sample"] == "primary"]
    assert primary["status"].eq("fit").all()
    assert "participant_intercept" in set(primary.loc[primary["effect"] == "random_intercept_sd", "term"])
    assert "stimulus_intercept" in set(primary.loc[primary["effect"] == "random_intercept_sd", "term"])
    item_accuracy = pd.read_csv(tmp_path / "item_accuracy.csv")
    assert item_accuracy["stimulus_id"].nunique() > 1
    assert item_accuracy["accuracy_pct"].between(0, 100).all()
