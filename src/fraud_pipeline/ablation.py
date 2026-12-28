"""Two choices the design made without measuring: the raw `Time` feature and the split by time.

    uv run python -m fraud_pipeline.ablation

Uses the training and validation splits only. The test split was scored once and stays that way,
so nothing here is a reason to swap the served model without new test data.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_pipeline import compare, ingest, split, threshold, train
from fraud_pipeline import config as config_module
from fraud_pipeline.evaluate import pr_auc, summary
from fraud_pipeline.schema import FEATURES, TARGET

MODELS = ("boosting, class weights", "logistic, class weights")
SERVED = "raw seconds"
N_BOOT = 2000
RANDOM_SPLITS = 5


def time_variants(x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        SERVED: x,
        # Hour 0 is the first transaction, not midnight: the dataset doesn't give the clock time.
        "hour of day": x.assign(Time=x["Time"] / 3600 % 24),
        "left out": x.drop(columns="Time"),
    }


def paired_interval(y, scores, reference, n: int = N_BOOT, seed: int = 0) -> list[float]:
    """95% interval of the PR-AUC difference, both models scored on the same resampled rows."""
    rng = np.random.default_rng(seed)
    y, scores, reference = np.asarray(y), np.asarray(scores), np.asarray(reference)
    gaps = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].any():
            gaps.append(pr_auc(y[i], scores[i]) - pr_auc(y[i], reference[i]))
    return [round(float(v), 4) for v in np.percentile(gaps, [2.5, 97.5])]


def time_feature(splits: split.Splits, seed: int, review_eur: float) -> dict:
    y, yv = splits.train[TARGET], splits.validation[TARGET]
    amount = splits.validation["Amount"].to_numpy()
    inputs = time_variants(splits.train[FEATURES])
    inputs_v = time_variants(splits.validation[FEATURES])
    out = {}
    for name in MODELS:
        rows, reference = {}, None
        for variant, x in inputs.items():
            model = compare.candidates(seed)[name]
            folds = compare.cross_validate(model, x, y)
            scores = model.fit(x, y).predict_proba(inputs_v[variant])[:, 1]
            reference = scores if variant == SERVED else reference
            best = threshold.choose(threshold.sweep(yv, scores, amount, review_eur))
            rows[variant] = {
                "cv_pr_auc_folds": [round(s, 4) for s in folds],
                "cv_pr_auc_mean": round(float(np.mean(folds)), 4),
                "validation": {k: round(v, 4) for k, v in summary(yv, scores).items()},
                "cheapest_cost_per_1000": round(float(best["cost_per_1000"]), 2),
            }
            if variant != SERVED:
                rows[variant]["pr_auc_gap_95"] = paired_interval(yv, scores, reference)
            print(name, "|", variant, rows[variant], flush=True)
        out[name] = rows
    return out


def random_split(splits: split.Splits, seed: int) -> dict:
    """The served model on random splits of the same rows, sized like the real ones."""
    pool = pd.concat([splits.train, splits.validation])
    runs = []
    for i in range(RANDOM_SPLITS):
        fit, held = train_test_split(
            pool, test_size=len(splits.validation), stratify=pool[TARGET], random_state=seed + i
        )
        model = compare.candidates(seed)[threshold.CHOSEN]
        model.fit(fit[FEATURES], fit[TARGET])
        result = summary(held[TARGET], model.predict_proba(held[FEATURES])[:, 1])
        runs.append(
            {"frauds": int(held[TARGET].sum())} | {k: round(v, 4) for k, v in result.items()}
        )
        print("random split", runs[-1], flush=True)
    return {"runs": runs, "pr_auc_mean": round(float(np.mean([r["pr_auc"] for r in runs])), 4)}


def main(out: Path = Path("reports/ablation.json")) -> dict:
    cfg, config_sha = config_module.load()
    splits = split.by_time(ingest.load(cfg), cfg.split)
    split.check_no_leakage(splits, FEATURES)
    results = {
        "time_feature": time_feature(splits, cfg.seed, cfg.costs.review_eur),
        "random_split": random_split(splits, cfg.seed),
    }
    report = train.metadata(cfg, config_sha, results)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
