"""Do the published validation numbers still come out of this code and these library versions?

    uv run python -m fraud_pipeline.train
    uv run python -m fraud_pipeline.threshold
    uv run python -m fraud_pipeline.reproduce

Compares the reports just written with the ones committed at HEAD, and exits non-zero if a
number moved. CI runs it on every pull request, so a library upgrade can't change the results
in the README unnoticed. If a change is intended, commit the new reports with it.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

REPORTS = ("reports/baseline.json", "reports/threshold.json")
COMPARED = ("data_sha256", "config_sha256", "model", "threshold", "validation")
# Reports round money and counts to 2 decimals, so for those this means "the same".
TOLERANCE = 0.005


def differences(old, new, where: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for key in sorted(old.keys() | new.keys()):
            name = f"{where}.{key}" if where else key
            if key not in old or key not in new:
                out.append(f"{name}: only in the {'new' if key in new else 'committed'} report")
            else:
                out += differences(old[key], new[key], name)
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [
            line
            for i, (a, b) in enumerate(zip(old, new, strict=True))
            for line in differences(a, b, f"{where}[{i}]")
        ]
    numbers = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (old, new))
    # NaN is never close to anything, itself included, so a metric that broke is reported.
    same = math.isclose(old, new, rel_tol=0, abs_tol=TOLERANCE) if numbers else old == new
    return [] if same else [f"{where}: {old} -> {new}"]


def compare(committed: dict, fresh: dict, head: str) -> list[str]:
    if fresh.get("git", {}).get("commit") != head:
        # Without this, a skipped training step would compare the committed file with itself.
        return ["not regenerated at this commit; run the training steps first"]
    return differences(*({k: r[k] for k in COMPARED if k in r} for r in (committed, fresh)))


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def main() -> int:
    head = git("rev-parse", "HEAD").strip()
    failed = False
    for path in REPORTS:
        committed = json.loads(git("show", f"HEAD:{path}"))
        fresh = json.loads(Path(path).read_text(encoding="utf-8"))
        found = compare(committed, fresh, head)
        versions = f"scikit-learn {committed['sklearn']} -> {fresh['sklearn']}"
        print(f"{path} ({versions}): {'CHANGED' if found else 'same numbers'}")
        for line in found:
            print(f"  {line}")
        failed |= bool(found)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
