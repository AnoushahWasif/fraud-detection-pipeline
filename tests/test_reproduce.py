import copy
import json

import pytest

from fraud_pipeline import reproduce

HEAD = "a" * 40
REPORT = {
    "data_sha256": "d",
    "config_sha256": "c",
    "git": {"commit": HEAD, "dirty": False},
    "sklearn": "1.10.0",
    "model": "boosting",
    "threshold": 0.8126,
    "validation": {
        "pr_auc": 0.8467,
        "at_threshold": {"cost_per_1000": 9.18, "frauds_caught": 43.0},
        "missed_fraud_amounts": [0.0, 108.51],
    },
}
COMMITTED = REPORT | {"git": {"commit": "b" * 40, "dirty": False}, "sklearn": "1.9.1"}


def changed(change):
    new = copy.deepcopy(REPORT)
    change(new)
    return new


def test_same_numbers_from_another_version_pass():
    new = changed(lambda r: r.update(sklearn="1.11.0", model_sha256="other"))
    new["validation"]["pr_auc"] += 1e-9
    assert reproduce.compare(REPORT, new, HEAD) == []


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda r: r["validation"].update(pr_auc=0.80), "validation.pr_auc: 0.8467 -> 0.8"),
        (lambda r: r["validation"].update(pr_auc=float("nan")), "validation.pr_auc"),
        (lambda r: r["validation"]["at_threshold"].update(frauds_caught=42.0), "frauds_caught"),
        (lambda r: r["validation"].update(missed_fraud_amounts=[0.0]), "missed_fraud_amounts"),
        (lambda r: r["validation"]["missed_fraud_amounts"].__setitem__(1, 9.0), "amounts[1]"),
        (lambda r: r["validation"].pop("pr_auc"), "only in the committed report"),
        (lambda r: r["validation"].update(extra=1), "only in the new report"),
        (lambda r: r.pop("threshold"), "threshold: only in the committed"),
        (lambda r: r.update(threshold=0.7), "threshold: 0.8126 -> 0.7"),
        (lambda r: r.update(data_sha256="x"), "data_sha256: d -> x"),
    ],
)
def test_a_moved_number_is_named(change, named):
    found = reproduce.compare(REPORT, changed(change), HEAD)
    assert len(found) == 1 and named in found[0]


def test_a_report_that_was_not_regenerated_fails():
    stale = changed(lambda r: r["git"].update(commit="b" * 40))
    assert "not regenerated" in reproduce.compare(REPORT, stale, HEAD)[0]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A folder with reports in it, and a git that has the original ones committed."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()

    def git(command, target):
        return {"rev-parse": f"{HEAD}\n", "show": json.dumps(COMMITTED)}[command]

    monkeypatch.setattr(reproduce, "git", git)


def write(report):
    for path in reproduce.REPORTS:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f)


def test_the_command_compares_with_head(repo, capsys):
    write(COMMITTED)
    assert reproduce.main() == 1  # training never ran, so these are the committed files

    write(REPORT)
    assert reproduce.main() == 0

    write(changed(lambda r: r.update(threshold=0.5)))
    assert reproduce.main() == 1
    assert "threshold: 0.8126 -> 0.5" in capsys.readouterr().out
