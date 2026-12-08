"""Supervised text classification pipeline with leakage-free train/test evaluation."""

import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.core.exceptions import ValidationAppError
from app.ml.preprocessing import ENGLISH_STOPWORDS, normalize_text
from app.ml.similarity import ReferenceRecordInput

logger = logging.getLogger(__name__)


@dataclass
class ClassifierPrediction:
    available: bool
    status: str
    predicted_label: Optional[str]
    confidence_percentage: Optional[float]
    confidence_supported: bool
    model_type: Optional[str]
    explanation: str
    class_probabilities: Optional[Dict[str, float]] = None


class SupervisedClassifierManager:
    """Manages validation, training, persistence, and inference for the supervised classifier."""

    BUNDLE_FILENAME = "classifier_bundle.joblib"
    METADATA_FILENAME = "model_metadata.json"

    def __init__(
        self,
        model_dir: Path,
        min_samples: int = 12,
        min_samples_per_class: int = 4,
        test_ratio: float = 0.25,
        random_state: int = 42,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.bundle_path = self.model_dir / self.BUNDLE_FILENAME
        self.metadata_path = self.model_dir / self.METADATA_FILENAME
        self.min_samples = min_samples
        self.min_samples_per_class = min_samples_per_class
        self.test_ratio = test_ratio
        self.random_state = random_state

        self._pipeline: Optional[Pipeline] = None
        self._metadata: Optional[dict] = None
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if self.bundle_path.exists() and self.metadata_path.exists():
            try:
                self._pipeline = joblib.load(self.bundle_path)
                self._metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                logger.info("Loaded trained supervised classifier (%s).", self._metadata.get("algorithm"))
            except Exception as exc:
                logger.warning("Failed to load saved classifier artifact: %s", exc)
                self._pipeline = None
                self._metadata = None

    @property
    def is_trained(self) -> bool:
        return self._pipeline is not None and self._metadata is not None

    def get_status(self) -> dict:
        if not self.is_trained or self._metadata is None:
            return {
                "trained": False,
                "status": "not_trained",
                "message": (
                    "Supervised classifier is not trained. Similarity analysis remains fully functional, "
                    "but category/overlap classification requires valid labeled training data."
                ),
                "algorithm": None,
                "trained_at": None,
                "classes": [],
                "class_distribution": {},
                "total_training_records": 0,
                "metrics": None,
                "instructions": (
                    f"Upload a CSV dataset containing 'overlap_label' with at least {self.min_samples} labeled "
                    f"records, at least 2 distinct classes, and at least {self.min_samples_per_class} records per class, "
                    "then trigger training from Dataset Management."
                ),
            }

        return {
            "trained": True,
            "status": "trained",
            "message": f"Supervised classifier ({self._metadata['algorithm_display']}) is active and ready.",
            "algorithm": self._metadata["algorithm"],
            "trained_at": self._metadata["trained_at"],
            "classes": self._metadata["classes"],
            "class_distribution": self._metadata["class_distribution"],
            "total_training_records": self._metadata["total_training_records"],
            "metrics": self._metadata["metrics"],
            "instructions": None,
        }

    def validate_training_records(self, records: Sequence[ReferenceRecordInput]) -> tuple[List[str], List[str], Dict[str, int]]:
        """Validate labeled records and return normalized texts, labels, and class counts."""
        texts: List[str] = []
        labels: List[str] = []

        for rec in records:
            if rec.overlap_label and rec.overlap_label.strip():
                combined = normalize_text(f"{rec.project_title} {rec.project_abstract}")
                if combined:
                    texts.append(combined)
                    labels.append(rec.overlap_label.strip())

        if len(texts) < self.min_samples:
            raise ValidationAppError(
                f"Insufficient labeled records for supervised training: found {len(texts)}, "
                f"but at least {self.min_samples} labeled records are required."
            )

        counts = dict(sorted(Counter(labels).items()))
        if len(counts) < 2:
            raise ValidationAppError(
                "Supervised classification requires at least 2 distinct 'overlap_label' classes."
            )

        undersized = {cls: cnt for cls, cnt in counts.items() if cnt < self.min_samples_per_class}
        if undersized:
            details = ", ".join(f"{cls} ({cnt})" for cls, cnt in undersized.items())
            raise ValidationAppError(
                f"Each class needs at least {self.min_samples_per_class} labeled records for a stratified "
                f"train/test split. Insufficient class counts: {details}."
            )

        return texts, labels, counts

    def train(self, records: Sequence[ReferenceRecordInput], algorithm: str = "logistic_regression") -> dict:
        """Train and evaluate a supervised classifier without data leakage."""
        texts, labels, counts = self.validate_training_records(records)

        # Ensure test split contains at least one sample per class.
        n_classes = len(counts)
        test_size = max(int(round(len(texts) * self.test_ratio)), n_classes)
        if len(texts) - test_size < n_classes:
            raise ValidationAppError("Not enough samples to form both training and stratified test splits.")

        X_train, X_test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=test_size,
            random_state=self.random_state,
            stratify=labels,
        )

        vectorizer = TfidfVectorizer(
            lowercase=False,
            stop_words=list(ENGLISH_STOPWORDS),
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=10000,
            token_pattern=r"(?u)\b[a-z0-9]+(?:-[a-z0-9]+)*\b",
        )

        if algorithm == "logistic_regression":
            estimator = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=self.random_state,
                C=1.0,
            )
            algorithm_display = "Logistic Regression (TF-IDF)"
        elif algorithm == "linear_svm":
            min_train_class = min(Counter(y_train).values())
            cv_folds = min(3, min_train_class)
            base_svm = LinearSVC(class_weight="balanced", random_state=self.random_state)
            if cv_folds >= 2:
                estimator = CalibratedClassifierCV(base_svm, cv=cv_folds, method="sigmoid")
                algorithm_display = "Calibrated Linear SVM (TF-IDF)"
            else:
                estimator = base_svm
                algorithm_display = "Linear SVM (TF-IDF)"
        else:
            raise ValidationAppError(f"Unsupported classifier algorithm: {algorithm}")

        # Fit strictly on X_train inside Pipeline to prevent TF-IDF leakage from X_test.
        eval_pipeline = Pipeline([
            ("tfidf", vectorizer),
            ("clf", estimator),
        ])
        eval_pipeline.fit(X_train, y_train)
        y_pred = eval_pipeline.predict(X_test)

        metrics = {
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "macro_precision": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "macro_recall": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        }

        # Refit final production pipeline on all validated labeled records after honest held-out evaluation.
        final_vectorizer = TfidfVectorizer(
            lowercase=False,
            stop_words=list(ENGLISH_STOPWORDS),
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=10000,
            token_pattern=r"(?u)\b[a-z0-9]+(?:-[a-z0-9]+)*\b",
        )
        if algorithm == "logistic_regression":
            final_estimator = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=self.random_state,
                C=1.0,
            )
        else:
            min_full_class = min(counts.values())
            cv_folds = min(3, min_full_class)
            base_svm = LinearSVC(class_weight="balanced", random_state=self.random_state)
            if cv_folds >= 2:
                final_estimator = CalibratedClassifierCV(base_svm, cv=cv_folds, method="sigmoid")
            else:
                final_estimator = base_svm

        final_pipeline = Pipeline([
            ("tfidf", final_vectorizer),
            ("clf", final_estimator),
        ])
        final_pipeline.fit(texts, labels)

        metadata = {
            "algorithm": algorithm,
            "algorithm_display": algorithm_display,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "classes": sorted(counts.keys()),
            "class_distribution": counts,
            "total_training_records": len(texts),
            "metrics": metrics,
        }

        joblib.dump(final_pipeline, self.bundle_path)
        self.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        self._pipeline = final_pipeline
        self._metadata = metadata
        logger.info("Trained %s on %d records; test accuracy=%.4f", algorithm, len(texts), metrics["accuracy"])
        return self.get_status()

    def clear_model(self) -> None:
        """Remove persisted model artifacts (e.g., if dataset is cleared or reset)."""
        self._pipeline = None
        self._metadata = None
        if self.bundle_path.exists():
            self.bundle_path.unlink()
        if self.metadata_path.exists():
            self.metadata_path.unlink()

    def predict(self, title: str, abstract: str) -> ClassifierPrediction:
        """Run inference if a valid trained model exists; otherwise return honest unavailable status."""
        if not self.is_trained or self._pipeline is None or self._metadata is None:
            return ClassifierPrediction(
                available=False,
                status="not_trained",
                predicted_label=None,
                confidence_percentage=None,
                confidence_supported=False,
                model_type=None,
                explanation=(
                    "No supervised classifier is currently trained. Upload a labeled CSV dataset containing "
                    "the 'overlap_label' column and train the model in Dataset Management to enable classification."
                ),
                class_probabilities=None,
            )

        normalized = normalize_text(f"{title} {abstract}")
        if not normalized:
            return ClassifierPrediction(
                available=False,
                status="invalid_input",
                predicted_label=None,
                confidence_percentage=None,
                confidence_supported=False,
                model_type=self._metadata.get("algorithm_display"),
                explanation="Input yielded no valid tokens for classification.",
                class_probabilities=None,
            )

        pred_label = str(self._pipeline.predict([normalized])[0])
        clf_step = self._pipeline.named_steps["clf"]
        confidence_pct: Optional[float] = None
        class_probs: Optional[Dict[str, float]] = None
        confidence_supported = hasattr(clf_step, "predict_proba")

        if confidence_supported:
            probs = self._pipeline.predict_proba([normalized])[0]
            classes = [str(c) for c in self._pipeline.classes_]
            class_probs = {
                cls_name: round(float(prob) * 100.0, 2)
                for cls_name, prob in sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
            }
            confidence_pct = class_probs.get(pred_label)
            explanation = (
                f"Predicted label '{pred_label}' using {self._metadata['algorithm_display']} "
                f"with {confidence_pct:.1f}% estimated probability based on patterns learned from "
                f"{self._metadata['total_training_records']} labeled reference records."
            )
        else:
            explanation = (
                f"Predicted label '{pred_label}' using {self._metadata['algorithm_display']}. "
                "Probability confidence is not reported because this model configuration outputs uncalibrated margins."
            )

        return ClassifierPrediction(
            available=True,
            status="trained",
            predicted_label=pred_label,
            confidence_percentage=confidence_pct,
            confidence_supported=confidence_supported,
            model_type=self._metadata.get("algorithm_display"),
            explanation=explanation,
            class_probabilities=class_probs,
        )
