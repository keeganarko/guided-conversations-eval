"""Check the published tables against the real 576-trace suite in CI."""

import subprocess
import sys
from pathlib import Path


def test_published_replay() -> None:
    root = Path(__file__).resolve().parents[1]
    report = subprocess.run(
        [sys.executable, "scripts/replay.py", "--check"],
        cwd=root,
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout
    assert "| `claim8` | 499 | 30 | 2 | 45 |" in report
    assert report.count("](../results/") == 17
    assert report.count("| Single-digit integer |") == 7
    assert report.count("| Other number |") == 6
    assert report.count("| Text |") == 4
