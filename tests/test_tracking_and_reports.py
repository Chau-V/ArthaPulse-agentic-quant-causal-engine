import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_pipeline  # noqa: E402

from arthapulse.tracking import log_run  # noqa: E402


class TestTracking(unittest.TestCase):
    def test_log_run_is_safe_without_a_working_backend(self):
        with patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "nosuchscheme://x"}):  # not a valid MLflow backend
            self.assertFalse(log_run("t", {"a": 1}, {"m": 1.0}))

    def test_log_run_records_metrics_and_skips_bad_numbers(self):
        try:
            import mlflow
        except ImportError:
            self.skipTest("mlflow not installed")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            uri = f"sqlite:///{Path(d, 'm.db').as_posix()}"
            with patch.dict(os.environ, {"MLFLOW_TRACKING_URI": uri}):
                self.assertTrue(log_run("unit-test", {"k": "v"}, {"ok": 1.5, "nan": float("nan"), "none": None}, {"t": "x"}))
            mlflow.set_tracking_uri(uri)
            runs = mlflow.search_runs(experiment_names=["unit-test"])
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs["metrics.ok"].iloc[0], 1.5)
            self.assertNotIn("metrics.nan", runs.columns)


class TestBenchmark(unittest.TestCase):
    def test_cold_and_warm_runs_are_reported(self):
        fake = {"counts": {"total_scanned": 3, "anomalies_count": 1}, "meta": {"title": "t"}}
        with patch.object(benchmark_pipeline, "run_radar", return_value=fake):
            res = benchmark_pipeline.benchmark("Equity Cash", "NIFTY 50", "1D", 3, False)
        self.assertEqual(res["symbols_scanned"], 3)
        self.assertGreaterEqual(res["scan_seconds_max"], res["scan_seconds_min"])


if __name__ == "__main__":
    unittest.main()


class TestTestSuiteRunner(unittest.TestCase):
    def test_junit_summary(self):
        import run_test_suite

        xml = (
            '<testsuites><testsuite><testcase classname="tests.test_a.TestX" name="t1" time="0.5"/>'
            '<testcase classname="tests.test_a.TestX" name="t2" time="0.1"><failure message="x"/></testcase>'
            '<testcase classname="tests.test_b.TestY" name="t3" time="0.2"><skipped/></testcase></testsuite></testsuites>'
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "j.xml")
            p.write_text(xml)
            r = run_test_suite.parse_junit(p)
        self.assertEqual((r["tests_total"], r["tests_failed"], r["tests_skipped"], r["tests_passed"]), (3, 1, 1, 1))
        self.assertEqual(r["per_file"]["test_a"]["tests"], 2)
