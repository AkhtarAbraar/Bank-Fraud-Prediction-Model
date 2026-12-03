"""One-off: export model.pkl -> model.joblib and verify inference parity.

Run from repo root: python api/export_model.py
"""
import hashlib
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost  # noqa: F401  (required before unpickling XGBClassifier)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PKL_PATH = ROOT / "api" / "models" / "model.pkl"
JOBLIB_PATH = ROOT / "api" / "models" / "model.joblib"

from api.app.model_service import CATEGORY_LEVELS, to_frame  # noqa: E402


def main() -> None:
    with open(PKL_PATH, "rb") as fh:
        model_pkl = pickle.load(fh)
    joblib.dump(model_pkl, JOBLIB_PATH)
    model_jbl = joblib.load(JOBLIB_PATH)

    assert type(model_jbl) is type(model_pkl), "type mismatch"
    assert model_jbl.feature_names_in_.tolist() == model_pkl.feature_names_in_.tolist()
    assert model_jbl.decision_threshold_ == model_pkl.decision_threshold_

    # Parity check: pickle vs joblib on a sample covering every category level.
    features = model_pkl.feature_names_in_.tolist()
    cat_cols = [c for c in CATEGORY_LEVELS if c in features]
    rows = [dict.fromkeys(features, 0.5)]
    for col in cat_cols:
        for level in CATEGORY_LEVELS[col]:
            row = dict.fromkeys(features, 0.5)
            row[col] = 1 if col == "email_is_free" else level
            rows.append(row)
    frame = to_frame(pd.DataFrame(rows), model_pkl)

    p1 = model_pkl.predict_proba(frame)[:, 1]
    p2 = model_jbl.predict_proba(frame)[:, 1]
    assert np.allclose(p1, p2, rtol=0, atol=1e-12), f"parity mismatch: {np.abs(p1-p2).max()}"

    version = hashlib.sha256(JOBLIB_PATH.read_bytes()).hexdigest()[:12]
    print(f"OK: {JOBLIB_PATH}")
    print(f"model_version: {version}")
    print(f"threshold: {model_pkl.decision_threshold_}")
    print(f"features: {len(features)}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
