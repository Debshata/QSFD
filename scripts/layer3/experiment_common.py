"""Shared provenance and I/O helpers for Layer 3 experiment scripts."""
from __future__ import annotations

import csv
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "layer3" / "raw"
PROC = ROOT / "results" / "layer3" / "processed"
for d in (RAW, PROC):
    d.mkdir(parents=True, exist_ok=True)


def provenance(experiment_id: str, **extra) -> dict:
    """Environment record saved with every raw result file."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = "unknown"
    vers = {}
    for pkg in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy"):
        try:
            vers[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            vers[pkg] = None
    return {"experiment_id": experiment_id, "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": commit, "python": sys.version.split()[0], "platform": platform.platform(), "versions": vers, **extra}


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))  # union, first-seen order
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
