#!/usr/bin/env python3
"""Run the whole test suite, summarise it per file, and optionally record it in MLflow.

Examples:
    python scripts/run_test_suite.py
    python scripts/run_test_suite.py --with-checks --mlflow
    python scripts/run_test_suite.py tests/test_zones.py -k prefix
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arthapulse.reporting import finish_report, start_report  # noqa: E402
from arthapulse.tracking import log_run  # noqa: E402


def parse_junit(xml_path: Path) -> dict[str, Any]:
    """Totals and per-file counts from a pytest JUnit XML file."""
    root = ET.parse(xml_path).getroot()
    per_file: dict[str, dict[str, float]] = defaultdict(lambda: {"tests": 0, "failed": 0, "skipped": 0, "seconds": 0.0})
    for case in root.iter("testcase"):
        name = case.get("classname", "").split(".")[1] if "." in case.get("classname", "") else case.get("classname", "")
        row = per_file[name or "unknown"]
        row["tests"] += 1
        row["seconds"] += float(case.get("time", 0.0))
        if case.find("failure") is not None or case.find("error") is not None:
            row["failed"] += 1
        elif case.find("skipped") is not None:
            row["skipped"] += 1
    total = sum(r["tests"] for r in per_file.values())
    failed = sum(r["failed"] for r in per_file.values())
    skipped = sum(r["skipped"] for r in per_file.values())
    return {"tests_total": total, "tests_failed": failed, "tests_skipped": skipped,
            "tests_passed": total - failed - skipped, "per_file": dict(per_file)}


def _count(pattern: str, text: str) -> int:
    m = re.search(pattern, text)
    return int(m.group(1)) if m else 0


def static_checks() -> dict[str, int]:
    """Run Ruff and mypy; return how many findings each reported (0 = clean)."""
    ruff = subprocess.run([sys.executable, "-m", "ruff", "check", ".", "--output-format", "concise"], capture_output=True, text=True)
    mypy = subprocess.run([sys.executable, "-m", "mypy"], capture_output=True, text=True)
    return {"ruff_findings": _count(r"Found (\d+) error", ruff.stdout + ruff.stderr),
            "mypy_errors": _count(r"Found (\d+) error", mypy.stdout + mypy.stderr)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pytest_args", nargs="*", help="optional pytest paths or options, e.g. tests/test_zones.py -k prefix")
    ap.add_argument("--with-checks", action="store_true", help="also run Ruff and mypy and record their finding counts")
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    a, extra = ap.parse_known_args(argv)
    report_path = None if a.no_save else start_report("test_suite")
    xml = Path("tmp") / f"junit_{time.strftime('%Y-%m-%d_%H%M%S')}.xml"
    xml.parent.mkdir(exist_ok=True)
    t = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}",
                           *a.pytest_args, *extra])
    seconds = time.perf_counter() - t
    res: dict[str, Any] = parse_junit(xml) if xml.exists() else {"tests_total": 0, "tests_failed": 0, "tests_skipped": 0, "tests_passed": 0, "per_file": {}}
    print("\n| test file | tests | failed | skipped | seconds |\n|---|---|---|---|---|")
    for name, r in sorted(res["per_file"].items()):
        print(f"| {name} | {int(r['tests'])} | {int(r['failed'])} | {int(r['skipped'])} | {r['seconds']:.1f} |")
    print(f"\ntests: {res['tests_total']} | passed {res['tests_passed']} | failed {res['tests_failed']} | "
          f"skipped {res['tests_skipped']} | {seconds:.1f} s | pytest exit code {proc.returncode}")
    checks = static_checks() if a.with_checks else {}
    if checks:
        print(f"ruff findings: {checks['ruff_findings']} | mypy errors: {checks['mypy_errors']}")
    metrics: dict[str, Any] = {k: v for k, v in res.items() if k != "per_file"} | checks | {"duration_seconds": seconds, "pytest_exit_code": proc.returncode}
    for name, r in res["per_file"].items():
        metrics[f"file_{name}_failed"] = r["failed"]
    if a.mlflow:
        log_run("arthapulse-test-suite", {"args": " ".join(a.pytest_args + extra) or "all tests", "with_checks": a.with_checks},
                metrics, artifacts=[str(p) for p in (xml, report_path) if p])
    finish_report(report_path, {"result": {k: v for k, v in metrics.items()}})
    if a.no_save and xml.exists():
        xml.unlink()
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
