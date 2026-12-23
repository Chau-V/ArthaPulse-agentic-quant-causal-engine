"""Save a copy of a script's screen output, with the settings needed to reproduce it."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn


class Tee:
    """Write everything to the screen and to a report file."""

    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for st in self.streams:
            st.write(text)
        return len(text)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


def start_report(prefix: str, folder: str = "reports") -> Path:
    """Start copying screen output to reports/<prefix>_<time>.txt and print a reproducibility header."""
    path = Path(folder) / f"{prefix}_{pd.Timestamp.now():%Y-%m-%d_%H%M%S}.txt"
    path.parent.mkdir(exist_ok=True)
    report_file = open(path, "w", encoding="utf-8")  # stays open until the program ends
    sys.stdout, sys.stderr = Tee(sys.stdout, report_file), Tee(sys.stderr, report_file)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    print(f"command: {' '.join(sys.argv)}\nrun at: {pd.Timestamp.now():%Y-%m-%d %H:%M:%S} | git commit: {commit or 'unknown'}")
    print(f"python {platform.python_version()} | pandas {pd.__version__} | numpy {np.__version__} | scikit-learn {sklearn.__version__}")
    return path


def finish_report(path: Path | None, payload: dict[str, Any]) -> None:
    """Print where the report is and write the machine-readable copy next to it."""
    if path is None:
        return
    print(f"\nreport saved: {path}")
    path.with_suffix(".json").write_text(json.dumps({"command": sys.argv, **payload}, indent=1, default=str), encoding="utf-8")
