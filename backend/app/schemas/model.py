"""Pydantic schemas for supervised model training and status."""

from typing import Dict, Optional
from pydantic import BaseModel, Field


class ModelTrainRequest(BaseModel):
    """Request options for training the supervised classifier."""

    algorithm: str = Field(
        default="logistic_regression",
        pattern="^(logistic_regression|linear_svm)$",
        description="Supervised algorithm: logistic_regression or linear_svm",
    )


class ModelMetrics(BaseModel):
    """Evaluation metrics computed strictly on the held-out test split."""

    train_samples: int
    test_samples: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float


class ModelStatusResponse(BaseModel):
    """Current supervised classifier status and metadata."""

    trained: bool
    status: str
    message: str
    algorithm: Optional[str] = None
    trained_at: Optional[str] = None
    classes: list[str] = Field(default_factory=list)
    class_distribution: Dict[str, int] = Field(default_factory=dict)
    total_training_records: int = 0
    metrics: Optional[ModelMetrics] = None
    instructions: Optional[str] = None
