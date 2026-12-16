"""Unduh artefak champion dari MLflow Registry + verifikasi sha.

Dijalankan dengan venv MLflow (bukan venv API):
  MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
  /opt/mlflow/.venv/bin/python api/pull_champion.py --out /tmp/champion
"""
import argparse
import hashlib
import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="bank-fraud-xgb")
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--artifact-path", default="champion_pkl")
    ap.add_argument("--out", default="/tmp/champion")
    args = ap.parse_args()

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    client = MlflowClient()
    mv = client.get_model_version_by_alias(args.name, args.alias)
    run_id = mv.run_id or mv.tags.get("run_id")
    if not run_id:
        raise SystemExit(f"model version v{mv.version} tidak membawa run_id")
    print(f"Registry: {args.name} v{mv.version} @ {args.alias} (run {run_id})")

    dst = Path(args.out)
    mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=args.artifact_path, dst_path=str(dst)
    )
    pkl = dst / args.artifact_path / "model.pkl"
    if not pkl.exists():
        listing = sorted(str(p) for p in dst.rglob("*"))
        raise SystemExit(f"artefak tidak ditemukan: {pkl}\nisi {dst}: {listing}")

    sha = hashlib.sha256(pkl.read_bytes()).hexdigest()[:12]
    expected = mv.tags.get("model_sha256_12")
    print(f"sha12 file : {sha}")
    print(f"sha12 tag  : {expected}")
    assert expected is None or sha == expected, "sha artefak != tag registry!"
    print(f"OK -> {pkl}")


if __name__ == "__main__":
    main()