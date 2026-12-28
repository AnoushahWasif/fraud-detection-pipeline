import json

import numpy as np
import pytest
from conftest import transactions

from fraud_pipeline import ablation, compare
from fraud_pipeline.schema import FEATURES
from fraud_pipeline.split import Splits

LOGISTIC = "logistic, class weights"


@pytest.fixture
def splits(monkeypatch):
    """No test split at all, so any use of it is an error."""
    monkeypatch.setattr(ablation, "MODELS", (LOGISTIC,))
    monkeypatch.setattr(ablation, "N_BOOT", 20)
    monkeypatch.setattr(ablation.threshold, "CHOSEN", LOGISTIC)
    t = transactions(1500, frauds=150)
    return Splits(t.iloc[:1000], t.iloc[1000:], None)


def test_only_time_differs_between_the_variants():
    x = transactions(50)[FEATURES]
    variants = ablation.time_variants(x)
    others = [c for c in FEATURES if c != "Time"]
    assert all(v[others].equals(x[others]) for v in variants.values())
    assert variants["raw seconds"].equals(x)
    assert "Time" not in variants["left out"]


def test_the_same_hour_on_both_days_is_the_same_value():
    x = transactions(2, frauds=1)[FEATURES].assign(Time=[3 * 3600.0, 27 * 3600.0])
    assert ablation.time_variants(x)["hour of day"]["Time"].tolist() == [3.0, 3.0]


def test_a_model_compared_with_itself_has_no_gap():
    y = np.array([0, 1] * 50)
    scores = np.random.default_rng(0).uniform(size=100)
    assert ablation.paired_interval(y, scores, scores, n=50) == [0.0, 0.0]
    low, high = ablation.paired_interval(y, y.astype(float), scores, n=50)
    assert 0 < low < high


def test_the_time_feature_is_measured_without_the_test_split(splits):
    rows = ablation.time_feature(splits, seed=0, review_eur=5)[LOGISTIC]
    assert set(rows) == {"raw seconds", "hour of day", "left out"}
    assert all(len(r["cv_pr_auc_folds"]) == compare.FOLDS for r in rows.values())
    assert "pr_auc_gap_95" not in rows["raw seconds"]
    assert len(rows["left out"]["pr_auc_gap_95"]) == 2


def test_random_splits_have_the_real_size_and_fraud_share(splits):
    out = ablation.random_split(splits, seed=0)
    assert [r["frauds"] for r in out["runs"]] == [50] * ablation.RANDOM_SPLITS
    json.dumps(out)
