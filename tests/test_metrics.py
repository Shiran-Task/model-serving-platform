import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.models import InferenceLog
from app.services.metrics import hash_inputs

# Reuse helpers that register + deploy tiny models.
from test_deployments import trained  # noqa: F401
from test_inference import predict, serve_custom, serve_sklearn
from test_routing import put, route

BODY = {"inputs": {"values": [1, 2]}}


def logs(factory):
    with factory() as db:
        return list(db.query(InferenceLog).order_by(InferenceLog.id))


def metrics(client, period=None, name="m"):
    params = {"period": period} if period else {}
    return client.get(f"/models/{name}/metrics", params=params)


def add_logs(factory, rows):
    """Insert log rows directly: (version, latency, confidence, status, age_minutes)."""
    now = datetime.now(timezone.utc)
    with factory() as db:
        for version, latency, confidence, status, age in rows:
            db.add(InferenceLog(
                model_name="m", version=version, request_id="r", input_hash="h",
                batch_size=1, latency_ms=latency, confidence=confidence,
                status_code=status, created_at=now - timedelta(minutes=age)))
        db.commit()


# ---------- logging ----------

def test_success_is_logged_without_raw_input(client, db_session_factory):
    serve_custom(client)
    secret = {"inputs": {"values": [123456.789, 2]}}

    response = predict(client, secret).json()

    (row,) = logs(db_session_factory)
    assert row.model_name == "m" and row.version == "v1"
    assert row.request_id == response["request_id"]
    assert row.status_code == 200 and row.batch_size == 1
    assert row.latency_ms > 0 and row.confidence is None
    expected = hashlib.sha256(
        json.dumps([secret["inputs"]], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert row.input_hash == expected
    with db_session_factory() as db:  # nothing in any column contains the input
        dump = db.execute(text("SELECT inference_logs::text FROM inference_logs")).scalar()
    assert "123456" not in dump


def test_hash_is_stable_and_key_order_independent():
    assert hash_inputs([{"a": 1, "b": 2}]) == hash_inputs([{"b": 2, "a": 1}])
    assert hash_inputs([{"a": 1}]) != hash_inputs([{"a": 2}])


def test_confidence_is_logged_for_classifier(client, trained, db_session_factory):
    serve_sklearn(client, trained)

    body = predict(client, {"inputs": {"features": trained["sample"]}}).json()

    (row,) = logs(db_session_factory)
    assert row.confidence == pytest.approx(body["confidence"])


def test_batch_is_one_request_with_batch_size(client, db_session_factory):
    serve_custom(client)

    response = client.post("/predict/m/batch", json={"inputs": [BODY["inputs"]] * 3})
    assert response.status_code == 200

    (row,) = logs(db_session_factory)
    assert row.batch_size == 3 and row.request_id == response.json()["request_id"]
    data = metrics(client).json()
    assert data["request_count"] == 1 and data["prediction_count"] == 3


def test_failures_are_logged_with_status(client, db_session_factory):
    serve_custom(client)

    assert predict(client, {"inputs": {"values": []}}).status_code == 422  # model rejects
    assert predict(client, {"inputs": {"values": ["x"]}}).status_code == 422  # schema
    client.post("/models/m/versions/v1/undeploy")
    assert predict(client, BODY).status_code == 503  # nothing running

    rows = logs(db_session_factory)
    assert [r.status_code for r in rows] == [422, 422, 503]
    assert [r.version for r in rows] == ["v1", "v1", None]  # unresolved -> NULL


def test_unknown_model_and_bad_body_are_not_logged(client, db_session_factory):
    serve_custom(client)

    assert predict(client, BODY, name="nope").status_code == 404
    assert predict(client, {"inputs": {}, "version": "v9"}).status_code == 404
    assert predict(client, {}).status_code == 422  # rejected by FastAPI

    assert logs(db_session_factory) == []


def test_logging_failure_does_not_break_inference(client, monkeypatch, db_session_factory):
    serve_custom(client)

    def broken_commit(self):
        raise RuntimeError("log db down")

    monkeypatch.setattr(Session, "commit", broken_commit)
    response = predict(client, BODY)
    monkeypatch.undo()

    assert response.status_code == 200
    assert logs(db_session_factory) == []
    assert predict(client, BODY).status_code == 200  # session still usable
    assert len(logs(db_session_factory)) == 1


# ---------- metrics endpoint ----------

def test_empty_dataset(client):
    serve_custom(client)

    response = metrics(client)

    assert response.status_code == 200
    body = response.json()
    assert body["period"] == "1h"
    assert (body["request_count"], body["error_count"], body["error_rate"]) == (0, 0, 0.0)
    assert body["prediction_count"] == 0 and body["throughput_rps"] == 0.0
    assert body["latency_ms"] == {"p50": None, "p95": None, "p99": None}
    assert body["confidence"]["count"] == 0 and body["confidence"]["mean"] is None
    assert sum(body["confidence"]["distribution"].values()) == 0
    assert len(body["confidence"]["distribution"]) == 10
    assert body["versions"] == []


def test_unknown_model_404(client):
    assert metrics(client, name="nope").status_code == 404


@pytest.mark.parametrize("period", ["abc", "0h", "-1h", "5", "5x", "1.5h", "31d", "721h", "99999999d", "h"])
def test_invalid_periods(client, period):
    serve_custom(client)
    assert metrics(client, period).status_code == 422


@pytest.mark.parametrize("period", ["1m", "30m", "24h", "7d", "30d", "720h"])
def test_valid_periods(client, period):
    serve_custom(client)
    assert metrics(client, period).status_code == 200


def test_counts_error_rate_and_throughput(client):
    serve_custom(client)
    for _ in range(3):
        predict(client, BODY)
    predict(client, {"inputs": {"values": []}})  # 422

    body = metrics(client, "1h").json()

    assert body["request_count"] == 4 and body["error_count"] == 1
    assert body["error_rate"] == 0.25
    assert body["prediction_count"] == 3  # failed request predicted nothing
    assert body["throughput_rps"] == pytest.approx(4 / 3600, rel=1e-3)


def test_period_window_filters_old_rows(client, db_session_factory):
    serve_custom(client)
    add_logs(db_session_factory, [("v1", 10, None, 200, 5), ("v1", 10, None, 200, 120)])

    assert metrics(client, "1h").json()["request_count"] == 1
    assert metrics(client, "3h").json()["request_count"] == 2
    assert metrics(client, "30m").json()["request_count"] == 1


def test_latency_percentiles_use_successful_requests_only(client, db_session_factory):
    serve_custom(client)
    rows = [("v1", float(i), None, 200, 1) for i in range(1, 101)]
    rows.append(("v1", 100000.0, None, 500, 1))  # error: excluded from latency
    add_logs(db_session_factory, rows)

    latency = metrics(client).json()["latency_ms"]

    assert latency["p50"] == pytest.approx(50.5)
    assert latency["p95"] == pytest.approx(95.05)
    assert latency["p99"] == pytest.approx(99.01)


def test_confidence_distribution(client, db_session_factory):
    serve_custom(client)
    add_logs(db_session_factory, [
        ("v1", 1, 0.05, 200, 1), ("v1", 1, 0.55, 200, 1), ("v1", 1, 0.59, 200, 1),
        ("v1", 1, 0.95, 200, 1), ("v1", 1, 1.0, 200, 1),
        ("v1", 1, None, 200, 1),     # no confidence: ignored
        ("v1", 1, 0.55, 500, 1),     # error: ignored
    ])

    confidence = metrics(client).json()["confidence"]

    assert confidence["count"] == 5
    assert confidence["mean"] == pytest.approx((0.05 + 0.55 + 0.59 + 0.95 + 1.0) / 5)
    distribution = confidence["distribution"]
    assert distribution["0.0-0.1"] == 1
    assert distribution["0.5-0.6"] == 2
    assert distribution["0.9-1.0"] == 2  # 0.95 and 1.0 (upper bound included)
    assert sum(distribution.values()) == 5


def test_per_version_metrics_match_routing(client):
    serve_custom(client, "v1")
    serve_custom(client, "v2")
    put(client, [route("v1", 100), route("v2", 0)])
    for _ in range(4):
        predict(client, BODY)
    predict(client, {**BODY, "version": "v2"})
    predict(client, {"version": "v2", "inputs": {"values": []}})  # 422 on v2

    body = metrics(client).json()
    by_version = {v["version"]: v for v in body["versions"]}

    assert set(by_version) == {"v1", "v2"}
    assert by_version["v1"]["request_count"] == 4 and by_version["v1"]["error_count"] == 0
    assert by_version["v2"]["request_count"] == 2 and by_version["v2"]["error_count"] == 1
    assert by_version["v2"]["error_rate"] == 0.5
    assert sum(v["request_count"] for v in body["versions"]) == body["request_count"] == 6


def test_metrics_are_per_model(client, db_session_factory):
    serve_custom(client)
    with db_session_factory() as db:
        db.add(InferenceLog(model_name="other", version="v1", request_id="r", input_hash="h",
                            batch_size=1, latency_ms=1.0, status_code=200,
                            created_at=datetime.now(timezone.utc)))
        db.commit()
    predict(client, BODY)

    assert metrics(client).json()["request_count"] == 1
