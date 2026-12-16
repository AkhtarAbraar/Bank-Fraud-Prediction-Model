"""Log run + registrasi model ke MLflow Registry.

Dipakai untuk dry-run lokal (Task 0) dan Fase B di VPS.
Tidak mengimpor pandas/sklearn — hanya mlflow + xgboost + pickle.

Contoh:
  # lokal
  .venv-mlflow-local/Scripts/python.exe tools/log_run.py \
      --tracking-uri http://127.0.0.1:5050 --registry trial-model --experiment local-trial

  # VPS lewat tunnel
  MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
  MLFLOW_TRACKING_USERNAME=admin MLFLOW_TRACKING_PASSWORD=... \
  .venv-mlflow-local/Scripts/python.exe tools/log_run.py
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import mlflow
from mlflow import MlflowClient

# Holdout month 3, XGBoost, threshold beku dari month 2 (README.md).
HOLDOUT_METRICS = {
    "auc_month3": 0.9134,
    "tpr_month3": 0.6868,
    "fpr_month3": 0.0876,
    "precision_month3": 0.0680,
}
BASE_PARAMS = {
    "model": "XGBoost",
    "train_months": "0-1",
    "tune_month": 2,
    "test_month": 3,
    "fpr_limit_pct": 5,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="api/models/model.pkl")
    ap.add_argument("--meta", default=None, help="JSON {params:{}, metrics:{}} (opsional)")
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    ap.add_argument("--registry", default="bank-fraud-xgb")
    ap.add_argument("--experiment", default="kasus-a-fraud")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    p = Path(args.model)
    raw = p.read_bytes()
    sha12 = hashlib.sha256(raw).hexdigest()[:12]
    model = pickle.loads(raw)

    if args.meta:
        meta = json.loads(Path(args.meta).read_text())
        params = {**BASE_PARAMS, **meta.get("params", {})}
        metrics = {**HOLDOUT_METRICS, **meta.get("metrics", {})}
        source = "run_meta.json"
    else:
        params = dict(BASE_PARAMS)
        metrics = dict(HOLDOUT_METRICS)
        source = "README.md holdout"

    params["n_features"] = len(model.feature_names_in_)
    metrics["decision_threshold"] = float(model.decision_threshold_)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=args.run_name or f"xgboost-sha{sha12}") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tag("model_sha256_12", sha12)
        mlflow.set_tag("metrics_source", source)

        # Artefak deploy: pickle mentah yang dipakai API (export_model.py).
        mlflow.log_artifact(str(p), artifact_path="champion_pkl")

        # Artefak Registry: wajib flavor ber-MLmodel. MLflow 3 -> models:/<model_id>.
        info = mlflow.xgboost.log_model(model, name="mlflow_model")
        mv = mlflow.register_model(info.model_uri, args.registry)

        client = MlflowClient()
        client.set_model_version_tag(args.registry, mv.version, "model_sha256_12", sha12)
        client.set_model_version_tag(args.registry, mv.version, "run_id", run.info.run_id)
        client.set_registered_model_alias(args.registry, "champion", mv.version)
        print(
            f"registered {args.registry} v{mv.version} sha12={sha12} run={run.info.run_id}"
        )


if __name__ == "__main__":
    main()