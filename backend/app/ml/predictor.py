"""Runtime urgency predictor: calibrated probabilities, cost-sensitive ML level,
expected urgency (queue tie-breaker), and SHAP top contributing factors."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np

from ..clinical.urgency import urgency_label
from .decision import decision_from_proba
from .features import FEATURE_COLUMNS, feature_label


class UrgencyPredictor:
    def __init__(self, artifact_path: Path | str | None = None):
        path = Path(artifact_path) if artifact_path else Path(__file__).resolve().parent / "artifacts" / "urgency_model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}. Run `python -m ml_training.train_urgency` first.")
        art = joblib.load(path)
        self.calibrated = art["calibrated"]
        self.explainer_model = art.get("explainer_model")
        self.feature_columns = list(art["feature_columns"])
        self.classes = [int(c) for c in art["classes"]]
        self.policy = dict(art["policy"])
        self.model_version = str(art["model_version"])
        self.scorer_kind = str(art.get("scorer_kind", "raw_hgb"))
        self.feature_version = str(art.get("feature_version", "features-1.0.0"))
        self.rules_version = str(art.get("rules_version", "clinical-rules-1.0.0"))
        self.shap_supported = bool(art.get("shap_supported", False))
        self._explainer = None
        self._explain_lock = threading.Lock()

    def _matrix(self, features: dict[str, float]) -> np.ndarray:
        return np.asarray([[float(features.get(c, float("nan"))) for c in self.feature_columns]], dtype=float)

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        X = self._matrix(features)
        proba = np.asarray(self.calibrated.predict_proba(X), dtype=float)
        row = proba[0]
        classes = self.classes
        probs = {str(c): round(float(p), 4) for c, p in zip(classes, row)}
        raw_level = int(classes[int(row.argmax())])
        ml_level = int(
            decision_from_proba(row.reshape(1, -1), classes=classes, **self.policy)[0]
        )
        expected_level = float(sum(int(c) * float(p) for c, p in zip(classes, row)))
        factors = self._top_factors(X, classes.index(ml_level))

        top_level = max(1, min(5, ml_level - 1)) if ml_level > 1 else 1
        uncertainty = float(1.0 - row.max())
        return {
            "probs": probs,
            "raw_level": raw_level,
            "ml_level": ml_level,
            "expected_level": round(expected_level, 3),
            "probability_next_more_urgent": round(float(sum(p for c, p in zip(classes, row) if c < ml_level)), 4),
            "uncertainty": round(uncertainty, 4),
            "top_factors": factors,
            "model_version": self.model_version,
            "scorer_kind": self.scorer_kind,
            "policy": self.policy,
            "ml_level_label": urgency_label(ml_level),
        }

    # ------------------------------------------------------------------
    def _top_factors(self, X: np.ndarray, class_index: int, k: int = 3) -> list[dict]:
        if not self.shap_supported or self.explainer_model is None:
            return []
        try:
            import shap

            with self._explain_lock:
                if self._explainer is None:
                    self._explainer = shap.TreeExplainer(self.explainer_model)
                sv = self._explainer.shap_values(X)
            arr = self._extract_class_vector(sv, class_index)
            if arr is None:
                return []
            arr = np.asarray(arr, dtype=float).reshape(-1)
            if len(arr) != len(self.feature_columns):
                return []
            order = np.argsort(-arr)
            out = []
            for idx in order:
                val = float(arr[idx])
                if val <= 1e-6:
                    continue
                name = self.feature_columns[int(idx)]
                out.append({"feature": name, "label": feature_label(name), "contribution": round(val, 3)})
                if len(out) >= k:
                    break
            return out
        except Exception:
            return []

    def _extract_class_vector(self, sv: Any, class_index: int) -> Optional[np.ndarray]:
        """Handle shap output shapes across versions: list per class, or (n,F,C), or (F,C)."""
        n_features = len(self.feature_columns)
        if isinstance(sv, list):
            if class_index < len(sv):
                a = np.asarray(sv[class_index])
                if a.ndim == 2:
                    return a[0]
                return a
            return None
        a = np.asarray(sv)
        if a.ndim == 3:  # (n_samples, n_features, n_classes)
            return a[0, :, class_index]
        if a.ndim == 2:
            if a.shape[0] == 1:
                return a[0]
            if a.shape[1] == len(self.classes) and a.shape[0] == n_features:
                return a[:, class_index]
            if a.shape[0] == n_features:
                return a[:, class_index] if a.shape[1] > class_index else a[:, 0]
            return a[0]
        if a.ndim == 1:
            return a
        return None
