"""Optional MLflow experiment tracking. Never stops a run if MLflow is missing or fails."""
from __future__ import annotations

import math
import os
import re
from typing import Any

DEFAULT_URI = "sqlite:///mlruns.db"


def _clean(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-. /]", "_", name).replace(" ", "_")


def log_run(
    experiment: str,
    params: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
    run_name: str | None = None,
    artifacts: list[str] | None = None,
) -> bool:
    """Record one run. Returns True if it was logged. Numbers that are missing or not finite are skipped."""
    try:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({_clean(k): str(v)[:500] for k, v in (params or {}).items()})
            mlflow.set_tags({_clean(k): str(v)[:5000] for k, v in (tags or {}).items()})
            for k, v in (metrics or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                    mlflow.log_metric(_clean(k), float(v))
            for path in artifacts or []:
                if os.path.exists(path):
                    mlflow.log_artifact(path)
        print(f"logged to MLflow experiment '{experiment}' (view: mlflow ui --backend-store-uri {os.environ.get('MLFLOW_TRACKING_URI', DEFAULT_URI)})")
        return True
    except Exception as exc:  # optional feature: report and carry on
        print(f"MLflow logging skipped: {exc}")
        return False
