"""Lightweight supervised routing ML (development-only)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from cortexroute.routing.features import extract_features
from cortexroute.routing.types import FEATURE_VERSION, QueryFeatures

DATASET_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "routing" / "routing-dev-synthetic-v1.json"
)
_RESOURCE_PKG = "cortexroute.routing.resources"
_RESOURCE_NAME = "routing-dev-synthetic-v1.json"


@dataclass(frozen=True)
class MLEvalResult:
    accuracy: float | None
    precision_macro: float | None
    recall_macro: float | None
    f1_macro: float | None
    confusion_matrix: list[list[int]] | None
    note: str


@dataclass(frozen=True)
class MLModelInfo:
    algorithm: str
    trained: bool
    training_samples: int
    validation_samples: int
    test_samples: int
    eval_result: MLEvalResult
    feature_version: str
    artifact_mode: str = "in_memory_only"
    development_only: bool = True
    evidence_mode: str = "simulated_synthetic_training"
    labels: tuple[str, ...] = ()


class MLRouter:
    """Train and predict with a lightweight classifier (dev-only)."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._model: Any = None
        self._labels: list[str] = []
        self._info: MLModelInfo | None = None

    def load_training_data(self, path: Path | None = None) -> list[dict[str, Any]]:
        if path is not None:
            if not path.exists():
                return []
            data = json.loads(path.read_text(encoding="utf-8"))
            return list(data.get("rows", []))
        try:
            payload = (
                resources.files(_RESOURCE_PKG).joinpath(_RESOURCE_NAME).read_text(encoding="utf-8")
            )
            data = json.loads(payload)
            return list(data.get("rows", []))
        except Exception:  # noqa: BLE001
            pass
        p = DATASET_PATH
        if not p.exists():
            return []
        data = json.loads(p.read_text(encoding="utf-8"))
        return list(data.get("rows", []))

    def train(self, prefer: str = "logistic_regression") -> MLModelInfo:
        rows = self.load_training_data()
        if len(rows) < 10:
            info = MLModelInfo(
                algorithm=prefer,
                trained=False,
                training_samples=0,
                validation_samples=0,
                test_samples=0,
                eval_result=MLEvalResult(
                    None, None, None, None, None, "insufficient_training_data"
                ),
                feature_version=FEATURE_VERSION,
                labels=(),
            )
            self._info = info
            return info

        X = []
        y = []
        for r in rows:
            feats = extract_features(str(r["query_text"]))
            X.append(feats.ordered_vector())
            y.append(str(r["label_model_key"]))
        X_arr = np.array(X, dtype=float)
        y_arr = np.array(y, dtype=str)
        labels = sorted(set(y_arr.tolist()))
        if len(labels) < 2:
            info = MLModelInfo(
                algorithm=prefer,
                trained=False,
                training_samples=len(rows),
                validation_samples=0,
                test_samples=0,
                eval_result=MLEvalResult(
                    None, None, None, None, None, "insufficient_class_diversity"
                ),
                feature_version=FEATURE_VERSION,
                labels=tuple(labels),
            )
            self._info = info
            return info

        # group-aware-ish simple split by stratify; reproducible
        X_train, X_tmp, y_train, y_tmp = train_test_split(
            X_arr, y_arr, test_size=0.3, random_state=self.seed, stratify=y_arr
        )
        X_val, X_test, _y_val, y_test = train_test_split(
            X_tmp, y_tmp, test_size=0.5, random_state=self.seed, stratify=y_tmp
        )

        if prefer == "random_forest":
            try:
                clf = RandomForestClassifier(n_estimators=50, random_state=self.seed, max_depth=5)
            except Exception:  # noqa: BLE001
                clf = LogisticRegression(random_state=self.seed, max_iter=200)
                prefer = "logistic_regression_fallback"
        else:
            clf = LogisticRegression(random_state=self.seed, max_iter=200)
            prefer = "logistic_regression"

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()
        self._model = clf
        self._labels = labels
        info = MLModelInfo(
            algorithm=prefer,
            trained=True,
            training_samples=len(X_train),
            validation_samples=len(X_val),
            test_samples=len(X_test),
            eval_result=MLEvalResult(
                accuracy=acc,
                precision_macro=float(p),
                recall_macro=float(r),
                f1_macro=float(f1),
                confusion_matrix=cm,
                note="synthetic_development_only_not_empirical_routing_accuracy",
            ),
            feature_version=FEATURE_VERSION,
            labels=tuple(labels),
        )
        self._info = info
        return info

    def predict(self, features: QueryFeatures) -> tuple[str | None, float | None, str]:
        if self._model is None or self._info is None or not self._info.trained:
            return None, None, "no_trained_artifact"
        x = np.array([features.ordered_vector()], dtype=float)
        pred = self._model.predict(x)[0]
        conf = None
        try:
            proba = self._model.predict_proba(x)[0]
            conf = float(np.max(proba))
        except Exception:  # noqa: BLE001
            conf = None
        return str(pred), conf, "ok"
