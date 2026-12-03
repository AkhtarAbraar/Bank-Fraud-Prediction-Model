"""Model loading + inference. Column order always from model.feature_names_in_."""
import hashlib
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import xgboost  # noqa: F401  (required before joblib unpickling of XGBClassifier)

from api.app.config import settings

# Trained category vocab (sorted unique values from fit months 0-1).
# Not stored inside the pickle — keep in sync with training data.
CATEGORY_LEVELS: dict[str, list] = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "email_is_free": [0, 1],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}


def to_frame(df: pd.DataFrame, model) -> pd.DataFrame:
    """Order/cast a raw DataFrame exactly as the model expects."""
    features = [str(c) for c in model.feature_names_in_]
    frame = df.reindex(columns=features)
    booster = model.get_booster()
    for col, ftype in zip(booster.feature_names, booster.feature_types):
        if ftype == "c":
            frame[col] = pd.Categorical(
                frame[col], categories=CATEGORY_LEVELS[col]
            )
        elif ftype == "int":
            frame[col] = frame[col].astype("int64")
        else:
            frame[col] = frame[col].astype("float64")
    return frame


@dataclass
class ModelService:
    model: object
    model_version: str
    threshold: float

    @classmethod
    def load(cls) -> "ModelService":
        path = settings.model_abs_path
        model = joblib.load(path)
        version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        threshold = float(getattr(model, "decision_threshold_", 0.5))
        return cls(model=model, model_version=version, threshold=threshold)

    def predict(self, features: dict, threshold: float | None = None) -> tuple[float, bool, float]:
        frame = to_frame(pd.DataFrame([features]), self.model)
        score = float(self.model.predict_proba(frame)[0, 1])
        thr = float(threshold) if threshold is not None else self.threshold
        return score, bool(np.greater_equal(score, thr)), thr
