from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import main


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "test.sqlite3")
    with TestClient(main.APP) as test_client:
        yield test_client


@pytest.mark.parametrize("method", sorted(main.METHODS))
def test_detection_methods_return_dataset_derived_results(client: TestClient, method: str):
    response = client.get("/api/overview", params={"method": method})
    assert response.status_code == 200
    result = response.json()
    assert result["total"] == 240
    assert result["normal"] + result["anomalies"] == result["total"]
    assert result["anomalies"] > 0
    assert result["active_users"] == 16
    unusual = next(event for event in result["events"] if event["user_id"] == "U104" and event["request_count"] == 115)
    assert unusual["behavior_deviation"] > 50
    assert "observed median" in unusual["behavior_explanation"]


def test_upload_validates_and_evaluates_ground_truth(client: TestClient):
    invalid = client.post(
        "/api/events/upload",
        files={"file": ("invalid.csv", b"user_id,timestamp\nU1,2026-01-01", "text/csv")},
    )
    assert invalid.status_code == 422

    content = (
        b"user_id,timestamp,endpoint,request_count,label\n"
        b"U1,2026-01-01T10:00:00Z,/home,3,normal\n"
        b"U2,2026-01-01T11:00:00Z,/login,80,anomaly\n"
        b"U3,2026-01-01T12:00:00Z,/search,5,0\n"
        b"U4,2026-01-01T13:00:00Z,/export,95,1\n"
        b"=1+1,2026-01-01T14:00:00Z,/home,3,normal\n"
    )
    uploaded = client.post(
        "/api/events/upload", files={"file": ("labeled.csv", content, "text/csv")}
    )
    assert uploaded.status_code == 200
    evaluation = client.get("/api/overview").json()["evaluation"]
    assert evaluation["valid_labels"] == 5
    assert len(evaluation["confusion_matrix"]) == 2
    assert evaluation["precision"] is not None
    assert evaluation["recall"] is not None
    assert evaluation["f1"] is not None
    assert "'=1+1" in client.get("/api/export.csv").text


def test_upload_rejects_malformed_numeric_fields(client: TestClient):
    response = client.post(
        "/api/events/upload",
        files={"file": ("bad.csv", b"user_id,timestamp,endpoint,request_count\nU1,2026-01-01T10:00:00Z,/home,not-a-number", "text/csv")},
    )
    assert response.status_code == 422


def test_simulation_export_report_and_investigation(client: TestClient):
    simulation = client.post("/api/simulate", json={"requests": 150, "failed_logins": 6})
    assert simulation.status_code == 200
    assert simulation.json()["event"]["risk_score"] > 0
    assert client.get("/api/overview").json()["total"] == 240

    csv = client.get("/api/export.csv")
    assert csv.status_code == 200 and "anomaly" in csv.text and "risk_score" in csv.text
    pdf = client.get("/api/report.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")

    event_id = client.get("/api/events").json()[0]["id"]
    reviewed = client.patch(f"/api/events/{event_id}/review", json={"reviewed": True})
    assert reviewed.status_code == 200 and reviewed.json()["reviewed"] is True
    note = client.post("/api/notes", json={"event_id": event_id, "note": "Check expected export activity."})
    assert note.status_code == 200
    assert len(client.get("/api/notes").json()) == 1


def test_activity_filters_use_full_dataset_scores(client: TestClient):
    all_rows = client.get("/api/events").json()
    filtered = client.get("/api/events", params={"user_id": "U104"}).json()
    assert filtered
    assert all(row["user_id"] == "U104" for row in filtered)
    original = {row["id"]: row["score"] for row in all_rows}
    assert all(original[row["id"]] == row["score"] for row in filtered)
    assert client.get("/api/events", params={"since_hours": 24}).status_code == 200


def test_source_dataset_download_has_unprocessed_activity_only(client: TestClient):
    response = client.get("/api/dataset.csv")
    assert response.status_code == 200
    assert "attachment" in response.headers["content-disposition"]
    lines = response.text.splitlines()
    assert len(lines) == 241
    assert lines[0].startswith("user_id,timestamp,ip_address")
    assert "anomaly" not in lines[0] and "risk_score" not in lines[0]
