"""Unit tests for NLP preprocessing, TF-IDF cosine similarity, and supervised classification."""

from pathlib import Path

import pytest

from app.core.exceptions import ValidationAppError
from app.ml.classifier import SupervisedClassifierManager
from app.ml.preprocessing import normalize_text, preprocess_text
from app.ml.similarity import ReferenceRecordInput, SimilarityEngine


def test_preprocessing_preserves_technical_terms_and_cleans_punctuation():
    raw = "  Real-Time C++, C#, .NET & TF-IDF Engine for Node.js Microservices!!  "
    normalized = normalize_text(raw)
    assert "cpp" in normalized
    assert "csharp" in normalized
    assert "dotnet" in normalized
    assert "tfidf" in normalized
    assert "nodejs" in normalized
    assert "real-time" in normalized
    assert "!" not in normalized

    prep = preprocess_text(raw, field_name="title", min_tokens=2)
    assert prep.token_count >= 7
    assert "cpp" in prep.content_tokens


def test_preprocessing_rejects_empty_or_punctuation_only_input():
    with pytest.raises(ValidationAppError):
        preprocess_text("   ", field_name="title")

    with pytest.raises(ValidationAppError):
        preprocess_text("!!! ??? ---", field_name="abstract", min_tokens=3)


def test_similarity_engine_ranks_matches_and_distinguishes_title_abstract():
    engine = SimilarityEngine()
    refs = [
        ReferenceRecordInput(
            project_id="R1",
            project_title="Federated Learning for Privacy-Preserving Chest X-Ray Diagnosis",
            project_abstract=(
                "Decentralized federated learning with differential privacy trains convolutional "
                "neural networks across hospital nodes on chest radiograph DICOM images."
            ),
        ),
        ReferenceRecordInput(
            project_id="R2",
            project_title="LoRaWAN Water Potability Monitoring Buoys",
            project_abstract=(
                "Solar sensor buoys track river dissolved oxygen, turbidity, and pH telemetry "
                "using low-power LoRaWAN wireless gateways."
            ),
        ),
        ReferenceRecordInput(
            project_id="R3",
            project_title="Federated Learning Privacy for Edge IoT",
            project_abstract=(
                "Edge IoT devices coordinate federated learning updates with lightweight differential "
                "privacy for distributed anomaly monitoring."
            ),
        ),
    ]

    result = engine.analyze(
        query_title="Federated Learning for Chest X-Ray Diagnosis",
        query_abstract=(
            "Hospital nodes train convolutional neural networks on chest radiograph DICOM images "
            "using federated learning and differential privacy."
        ),
        references=refs,
        top_k=5,
        related_threshold=0.15,
    )

    assert result.reference_count == 3
    assert len(result.top_matches) == 2
    assert result.top_matches[0].project_id == "R1"
    assert result.top_matches[1].project_id == "R3"
    assert result.top_matches[0].similarity_percentage > result.top_matches[1].similarity_percentage
    assert result.top_matches[0].title_similarity_percentage > 0
    assert result.top_matches[0].abstract_similarity_percentage > 0
    assert len(result.top_matches[0].shared_terms) > 0
    assert result.uniqueness_indicator == round(100.0 - result.highest_similarity_percentage, 2)


def test_similarity_engine_handles_empty_reference_corpus():
    engine = SimilarityEngine()
    result = engine.analyze(
        query_title="Quantum Error Mitigation Simulator",
        query_abstract="Simulating noisy intermediate-scale quantum circuits with zero-noise extrapolation.",
        references=[],
    )
    assert result.reference_count == 0
    assert result.highest_similarity_percentage == 0.0
    assert result.uniqueness_indicator == 100.0
    assert result.top_matches == []


def test_classifier_rejects_unlabeled_or_insufficient_data_and_trains_when_valid(tmp_path: Path):
    manager = SupervisedClassifierManager(
        model_dir=tmp_path / "models",
        min_samples=8,
        min_samples_per_class=4,
        test_ratio=0.25,
    )

    assert manager.is_trained is False
    pred_untrained = manager.predict("Some Title", "Some technical abstract text here.")
    assert pred_untrained.available is False
    assert pred_untrained.status == "not_trained"

    # Insufficient samples
    small_records = [
        ReferenceRecordInput("P1", "Solar Grid Forecasting", "Forecasting solar photovoltaic output.", "energy"),
        ReferenceRecordInput("P2", "Clinical Trial Retrieval", "Dense retrieval over oncology protocols.", "medical"),
    ]
    with pytest.raises(ValidationAppError):
        manager.train(small_records)

    # Valid labeled dataset across 2 distinct classes (6 per class = 12 records)
    labeled_records = []
    for i in range(6):
        labeled_records.append(
            ReferenceRecordInput(
                f"MED-{i}",
                f"Clinical Radiology Diagnostics {i}",
                "Convolutional neural networks classify DICOM chest radiograph scans and clinical patient records.",
                "healthcare_ai",
            )
        )
        labeled_records.append(
            ReferenceRecordInput(
                f"SEC-{i}",
                f"Kubernetes Zero-Trust eBPF Security {i}",
                "Linux eBPF kernel probes inspect network socket telemetry and enforce container micro-segmentation.",
                "cloud_security",
            )
        )

    status = manager.train(labeled_records, algorithm="logistic_regression")
    assert status["trained"] is True
    assert status["metrics"]["train_samples"] + status["metrics"]["test_samples"] == 12
    assert 0.0 <= status["metrics"]["accuracy"] <= 1.0

    # Verify persisted model reloads cleanly into a new manager instance
    reloaded = SupervisedClassifierManager(model_dir=tmp_path / "models")
    assert reloaded.is_trained is True
    prediction = reloaded.predict(
        "Hospital DICOM Radiograph Classifier",
        "Deep learning model for chest radiograph pathology screening across hospital clinics.",
    )
    assert prediction.available is True
    assert prediction.predicted_label == "healthcare_ai"
    assert prediction.confidence_supported is True
    assert prediction.confidence_percentage is not None

    # Also verify Linear SVM training option works
    svm_status = manager.train(labeled_records, algorithm="linear_svm")
    assert svm_status["trained"] is True
    assert svm_status["algorithm"] == "linear_svm"
