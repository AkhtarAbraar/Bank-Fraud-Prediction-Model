"""Dry-run lokal (Task 0): log run + registrasi model ke MLflow basic-auth.

Mirror alur Fase B tanpa pandas/sklearn, memakai model asli.

Windows — jalankan dengan env ini agar exit code 0:
  export MLFLOW_TRACKING_USERNAME=admin
  export MLFLOW_TRACKING_PASSWORD=local-trial-password-123
  export PYTHONIOENCODING=utf-8
  export MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=true
  export MLFLOW_DISABLE_AGENT_HINT=1

  .venv-mlflow-local/Scripts/python.exe tools/log_run_local_trial.py
"""
import argparse
import hashlib
import pickle
from pathlib import Path

import mlflow
from mlflow import MlflowClient

REGISTRY = "trial-model"
EXPERIMENT = "local-trial"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="api/models/model.pkl")
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5050")
    args = ap.parse_args()

    p = Path(args.model)
    raw = p.read_bytes()
    sha12 = hashlib.sha256(raw).hexdigest()[:12]
    model = pickle.loads(raw)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name="trial") as run:
        mlflow.log_metric("threshold", float(model.decision_threshold_))
        mlflow.log_param("n_features", len(model.feature_names_in_))
        mlflow.set_tag("model_sha256_12", sha12)
        mlflow.log_artifact(str(p), artifact_path="champion_pkl")

        # MLflow 3: model tersimpan sebagai LoggedModel -> models:/<model_id>.
        info = mlflow.xgboost.log_model(model, name="mlflow_model")
        mv = mlflow.register_model(info.model_uri, REGISTRY)

        client = MlflowClient()
        client.set_model_version_tag(REGISTRY, mv.version, "model_sha256_12", sha12)
        client.set_model_version_tag(REGISTRY, mv.version, "run_id", run.info.run_id)
        client.set_registered_model_alias(REGISTRY, "champion", mv.version)
        print(f"registered v{mv.version} sha12={sha12} run={run.info.run_id}")


if __name__ == "__main__":
    main()