"""Integration tests for FastAPI endpoints, CSV validation, SQLite persistence, and error handling."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _build_csv_bytes(rows: list[str], header: str = "project_id,project_title,project_abstract,overlap_label") -> bytes:
    return "\n".join([header] + rows).encode("utf-8")


def test_health_and_frontend_serving(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["database_connected"] is True
    assert body["classifier_trained"] is False

    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "Project Uniqueness Predictor" in html_res.text


def test_analyze_validation_and_history_persistence_across_restart(tmp_path: Path):
    settings = Settings(
        APP_ENV="test",
        DATABASE_PATH=str(tmp_path / "persist.db"),
        MODEL_DIR=str(tmp_path / "models"),
        AUTO_SEED_STARTER_DATA=False,
        SEMANTIC_ENABLED=False,
        EXTERNAL_RESEARCH_ENABLED=False,
    )

    app1 = create_app(custom_settings=settings)
    with TestClient(app1) as c1:
        # Invalid inputs return 422 without leaking local paths
        bad = c1.post("/api/analyze", json={"project_title": "   ", "project_abstract": "short"})
        assert bad.status_code == 422
        assert str(tmp_path) not in bad.text

        # Seed two reference records via API
        c1.post(
            "/api/dataset/records",
            json={
                "project_id": "REF-10",
                "project_title": "Autonomous Warehouse LiDAR SLAM Navigation",
                "project_abstract": "Mobile robot fuses 2D LiDAR scan matching with IMU odometry for indoor occupancy grid mapping.",
            },
        )
        c1.post(
            "/api/dataset/records",
            json={
                "project_id": "REF-11",
                "project_title": "Solar Microgrid Energy Auction Platform",
                "project_abstract": "Gradient boosted trees forecast rooftop photovoltaic generation for peer-to-peer neighborhood energy trading.",
            },
        )

        analyze_res = c1.post(
            "/api/analyze",
            json={
                "project_title": "Indoor LiDAR and IMU Robot Mapping",
                "project_abstract": "A mobile robot combines 2D LiDAR scan matching and inertial odometry for warehouse occupancy grid mapping.",
            },
        )
        assert analyze_res.status_code == 200
        report = analyze_res.json()
        analysis_id = report["analysis_id"]
        assert report["statistics"]["reference_projects_analyzed"] == 2
        assert report["top_matches"][0]["project_id"] == "REF-10"
        assert report["classification"]["available"] is False
        assert report["uniqueness"]["uniqueness_indicator"] == round(
            100.0 - report["uniqueness"]["highest_similarity_percentage"], 2
        )

    # Simulate backend restart with a fresh app instance pointing to the same SQLite DB
    app2 = create_app(custom_settings=settings)
    with TestClient(app2) as c2:
        hist = c2.get("/api/history")
        assert hist.status_code == 200
        assert hist.json()["total"] == 1
        assert hist.json()["items"][0]["analysis_id"] == analysis_id

        detail = c2.get(f"/api/history/{analysis_id}")
        assert detail.status_code == 200
        assert detail.json()["project_title"] == "Indoor LiDAR and IMU Robot Mapping"

        deleted = c2.delete(f"/api/history/{analysis_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True

        missing = c2.get(f"/api/history/{analysis_id}")
        assert missing.status_code == 404


def test_dataset_upload_validation_duplicates_and_model_training(client: TestClient):
    # Reject non-CSV extension
    non_csv = client.post(
        "/api/dataset/upload",
        files={"file": ("data.txt", b"hello", "text/plain")},
    )
    assert non_csv.status_code == 422

    # Reject missing required columns
    missing_cols = client.post(
        "/api/dataset/upload",
        files={"file": ("bad.csv", _build_csv_bytes(["1,Title"], header="project_id,project_title"), "text/csv")},
    )
    assert missing_cols.status_code == 422

    # Training before labeled data fails honestly
    untrained_attempt = client.post("/api/model/train", json={"algorithm": "logistic_regression"})
    assert untrained_attempt.status_code == 422

    # Upload valid labeled CSV (8 rows: 4 per class, plus 1 duplicate ID to verify duplicate detection)
    rows = [
        'C1,"Encrypted Federated Chest X-Ray","Decentralized hospital training on DICOM radiograph scans with differential privacy.",medical_ai',
        'C2,"Clinical Oncology Trial Retrieval","Hybrid BM25 and dense retrieval matching patient records to clinical trial criteria.",medical_ai',
        'C3,"Retinal Fundus Lesion Segmentation","U-Net convolutional segmentation detects diabetic retinopathy lesions in retinal scans.",medical_ai',
        'C4,"ECG Arrhythmia Edge Classifier","Wearable microcontroller classifies cardiac arrhythmia waveforms from single-lead ECG signals.",medical_ai',
        'S1,"Kubernetes eBPF Micro-Segmentation","Kernel eBPF socket probes map east-west cluster traffic and synthesize zero-trust network policies.",cybersecurity',
        'S2,"Solidity Smart Contract CFG Auditor","Graph neural networks inspect Solidity control-flow graphs to detect reentrancy vulnerabilities.",cybersecurity',
        'S3,"DNS Tunneling Anomaly Detector","Entropy and n-gram features detect covert command-and-control data exfiltration over DNS queries.",cybersecurity',
        'S4,"Hardware Trojan Gate Netlist Scanner","Graph attention classifier flags anomalous trigger gates inside synthesized ASIC circuit netlists.",cybersecurity',
        'S4,"Hardware Trojan Gate Netlist Scanner","Graph attention classifier flags anomalous trigger gates inside synthesized ASIC circuit netlists.",cybersecurity',
    ]
    csv_bytes = _build_csv_bytes(rows)

    # Dry-run preview does not insert into SQLite
    preview_res = client.post(
        "/api/dataset/upload?dry_run=true",
        files={"file": ("labeled.csv", csv_bytes, "text/csv")},
    )
    assert preview_res.status_code == 200
    preview_body = preview_res.json()
    assert preview_body["inserted_rows"] == 0
    assert preview_body["duplicates_detected"]["duplicate_id_count"] == 1

    # Actual import
    upload_res = client.post(
        "/api/dataset/upload?dry_run=false",
        files={"file": ("labeled.csv", csv_bytes, "text/csv")},
    )
    assert upload_res.status_code == 200
    assert upload_res.json()["inserted_rows"] == 8

    stats = client.get("/api/dataset/stats").json()
    assert stats["total_records"] == 8
    assert stats["labeled_records"] == 8
    assert stats["eligible_for_supervised_training"] is True

    # Train supervised classifier
    train_res = client.post("/api/model/train", json={"algorithm": "logistic_regression"})
    assert train_res.status_code == 200
    assert train_res.json()["trained"] is True

    # Analyze new project and verify classifier returns a real prediction
    analysis = client.post(
        "/api/analyze",
        json={
            "project_title": "Zero-Trust eBPF Policy Engine for Containers",
            "project_abstract": "Monitors Kubernetes container socket telemetry using Linux eBPF probes to enforce zero-trust policies.",
        },
    )
    assert analysis.status_code == 200
    clf = analysis.json()["classification"]
    assert clf["available"] is True
    assert clf["predicted_label"] == "cybersecurity"
    assert clf["confidence_supported"] is True

    # Delete a dataset record
    del_rec = client.delete("/api/dataset/records/C1")
    assert del_rec.status_code == 200
    assert del_rec.json()["deleted"] is True

    # Verify model status endpoint & history search/filtering
    status_res = client.get("/api/model/status")
    assert status_res.status_code == 200
    assert status_res.json()["trained"] is True

    filtered_hist = client.get("/api/history?search=Zero-Trust")
    assert filtered_hist.status_code == 200
    assert filtered_hist.json()["total"] == 1

    # Verify dataset records listing
    rec_list = client.get("/api/dataset/records?search=Kubernetes")
    assert rec_list.status_code == 200
    assert rec_list.json()["total"] >= 1


def test_empty_and_oversized_csv_upload_rejected(tmp_path: Path):
    settings = Settings(
        APP_ENV="test",
        DATABASE_PATH=str(tmp_path / "size_test.db"),
        MODEL_DIR=str(tmp_path / "models"),
        AUTO_SEED_STARTER_DATA=False,
        MAX_UPLOAD_SIZE_MB=1,
        SEMANTIC_ENABLED=False,
        EXTERNAL_RESEARCH_ENABLED=False,
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as c:
        empty_res = c.post(
            "/api/dataset/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert empty_res.status_code == 422

        oversized_bytes = b"a" * (1024 * 1024 + 64)
        big_res = c.post(
            "/api/dataset/upload",
            files={"file": ("huge.csv", oversized_bytes, "text/csv")},
        )
        assert big_res.status_code == 413
