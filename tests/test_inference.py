import json
import socket
import threading

import pytest
from sqlalchemy import text

from app.schemas.inference import MAX_BATCH_SIZE
from app.serving.cache import model_cache
from app.services import inference

# Reuse the trained sklearn/ONNX model fixture and helpers.
from test_deployments import custom_spec, deploy, trained  # noqa: F401

FEATURES_SCHEMA = {
    "type": "object",
    "properties": {
        "features": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 4,
            "maxItems": 4,
        }
    },
    "required": ["features"],
}
PREDICTION_SCHEMA = {"type": "object", "required": ["prediction"]}
CUSTOM_INPUT = {
    "type": "object",
    "properties": {"values": {"type": "array", "items": {"type": "number"}}},
    "required": ["values"],
}
CUSTOM_OUTPUT = {"type": "object", "required": ["sum", "mean", "label"]}


def register(client, version, framework, data, filename, input_schema, output_schema):
    response = client.post(
        "/models/m/versions",
        files={"artifact": (filename, data)},
        data={"metadata": json.dumps({
            "version": version, "framework": framework,
            "input_schema": input_schema, "output_schema": output_schema})},
    )
    assert response.status_code == 201, response.text


def serve_sklearn(client, trained, version="v1", output_schema=PREDICTION_SCHEMA):
    register(client, version, "sklearn", trained["pickle"], "m.pkl", FEATURES_SCHEMA, output_schema)
    assert deploy(client, version=version).json()["status"] == "running"


def serve_custom(client, version="v1"):
    register(client, version, "custom", custom_spec(), "s.json", CUSTOM_INPUT, CUSTOM_OUTPUT)
    assert deploy(client, version=version).json()["status"] == "running"


def predict(client, body, name="m"):
    return client.post(f"/predict/{name}", json=body)


# ---------- success paths ----------

def test_predict_sklearn_with_confidence(client, trained):
    serve_sklearn(client, trained)

    response = predict(client, {"inputs": {"features": trained["sample"]}})

    assert response.status_code == 200
    body = response.json()
    assert body["outputs"]["prediction"] == trained["label"]
    assert 0.5 <= body["confidence"] <= 1.0
    assert body["confidence"] == body["outputs"]["confidence"]
    assert body["version"] == "v1" and body["model"] == "m"
    assert body["latency_ms"] >= 0
    assert len(body["request_id"]) == 36


def test_predict_onnx(client, trained):
    register(client, "v1", "onnx", trained["onnx"], "m.onnx", FEATURES_SCHEMA, PREDICTION_SCHEMA)
    deploy(client)

    body = predict(client, {"inputs": {"features": trained["sample"]}}).json()

    assert body["outputs"]["prediction"] == trained["label"]
    assert body["confidence"] is None


def test_predict_custom(client):
    serve_custom(client)

    body = predict(client, {"inputs": {"values": [0.9, 0.7]}}).json()

    assert body["outputs"] == {"sum": 1.6, "mean": 0.8, "label": "high"}


def test_request_ids_are_unique(client):
    serve_custom(client)
    ids = {predict(client, {"inputs": {"values": [1]}}).json()["request_id"] for _ in range(3)}
    assert len(ids) == 3


# ---------- version selection ----------

def test_default_is_latest_running_version(client):
    serve_custom(client, "v1")
    serve_custom(client, "v2")
    body = {"inputs": {"values": [1]}}

    assert predict(client, body).json()["version"] == "v2"
    assert predict(client, {**body, "version": "v1"}).json()["version"] == "v1"

    client.post("/models/m/versions/v2/undeploy")
    assert predict(client, body).json()["version"] == "v1"
    assert predict(client, {**body, "version": "v2"}).status_code == 503


# ---------- batch ----------

def test_batch_matches_single_and_uses_one_version(client, trained):
    serve_sklearn(client, trained, "v1")
    serve_sklearn(client, trained, "v2")
    rows = [trained["sample"], [0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, -1.0]]

    batch = client.post(
        "/predict/m/batch", json={"version": "v1", "inputs": [{"features": r} for r in rows]}
    )

    assert batch.status_code == 200
    body = batch.json()
    assert body["version"] == "v1" and len(body["outputs"]) == 3
    for row, output in zip(rows, body["outputs"]):
        single = predict(client, {"version": "v1", "inputs": {"features": row}}).json()
        assert output == single["outputs"]
        assert output["confidence"] == single["confidence"]


def test_batch_size_limits(client):
    serve_custom(client)
    ok = [{"values": [1]}] * MAX_BATCH_SIZE

    assert client.post("/predict/m/batch", json={"inputs": ok}).status_code == 200
    assert client.post("/predict/m/batch", json={"inputs": ok + ok[:1]}).status_code == 422
    assert client.post("/predict/m/batch", json={"inputs": []}).status_code == 422


def test_batch_is_all_or_nothing(client):
    serve_custom(client)

    response = client.post(
        "/predict/m/batch",
        json={"inputs": [{"values": [1]}, {"values": ["x"]}]},
    )

    assert response.status_code == 422
    assert "inputs[1]" in response.json()["detail"]


# ---------- validation ----------

def test_input_schema_violation(client, trained):
    serve_sklearn(client, trained)

    for bad in ({"features": [1, 2]}, {"features": "abc"}, {}):
        response = predict(client, {"inputs": bad})
        assert response.status_code == 422


def test_request_body_validation(client):
    serve_custom(client)

    assert predict(client, {}).status_code == 422
    assert predict(client, {"inputs": [1, 2]}).status_code == 422
    assert predict(client, {"inputs": {}, "extra": 1}).status_code == 422
    assert predict(client, {"inputs": {"values": [1]}}, name="bad name").status_code == 422


def test_model_rejecting_input_is_422(client):
    # Permissive schema lets an empty list through; the model itself rejects it.
    register(client, "v1", "custom", custom_spec(), "s.json", {"type": "object"}, CUSTOM_OUTPUT)
    deploy(client)

    assert predict(client, {"inputs": {"values": []}}).status_code == 422


def test_output_schema_violation_is_500(client, trained):
    serve_sklearn(client, trained, output_schema={"type": "object", "required": ["missing"]})

    response = predict(client, {"inputs": {"features": trained["sample"]}})

    assert response.status_code == 500
    assert "output_schema" in response.json()["detail"]


# ---------- unavailable deployments ----------

def test_unknown_model_and_version(client):
    serve_custom(client)

    assert predict(client, {"inputs": {"values": [1]}}, name="nope").status_code == 404
    assert predict(client, {"version": "v9", "inputs": {"values": [1]}}).status_code == 404


def test_registered_stopped_and_failed_are_unavailable(client):
    register(client, "v1", "custom", custom_spec(), "s.json", CUSTOM_INPUT, CUSTOM_OUTPUT)
    body = {"inputs": {"values": [1]}}
    assert predict(client, body).status_code == 503  # registered only

    deploy(client)
    client.post("/models/m/versions/v1/undeploy")
    assert predict(client, body).status_code == 503  # stopped

    register(client, "v2", "sklearn", b"\x80\x04garbage", "m.pkl", CUSTOM_INPUT, CUSTOM_OUTPUT)
    assert deploy(client, version="v2").json()["status"] == "failed"
    assert predict(client, {**body, "version": "v2"}).status_code == 503  # failed


def test_running_but_not_loaded_is_unavailable(client):
    serve_custom(client)
    model_cache.clear()  # e.g. a different process without a loaded model

    assert predict(client, {"inputs": {"values": [1]}}).status_code == 503


def test_undeploy_during_prediction_is_503(client):
    serve_custom(client)
    (version_id,) = model_cache.keys()
    adapter = model_cache.get(version_id)
    real_predict = adapter.predict

    def undeploy_then_predict(payload):
        assert client.post("/models/m/versions/v1/undeploy").status_code == 200
        return real_predict(payload)  # adapter is closed now

    adapter.predict = undeploy_then_predict

    response = predict(client, {"inputs": {"values": [1]}})

    assert response.status_code == 503
    assert "stopped" in response.json()["detail"]


def test_unexpected_model_error_is_500_without_details(client):
    serve_custom(client)
    (version_id,) = model_cache.keys()

    def boom(payload):
        raise RuntimeError("secret internals")

    model_cache.get(version_id).predict = boom

    response = predict(client, {"inputs": {"values": [1]}})

    assert response.status_code == 500
    assert "secret" not in response.text


# ---------- bounded concurrency ----------

def test_busy_server_returns_429(client, monkeypatch):
    serve_custom(client)
    monkeypatch.setattr(inference, "_slots", threading.BoundedSemaphore(1))
    inference._slots.acquire()  # occupy the only slot

    response = predict(client, {"inputs": {"values": [1]}})

    assert response.status_code == 429
    inference._slots.release()
    assert predict(client, {"inputs": {"values": [1]}}).status_code == 200


def test_slot_released_after_failure(client, monkeypatch):
    serve_custom(client)
    monkeypatch.setattr(inference, "_slots", threading.BoundedSemaphore(1))

    # The model rejects an empty list (422); this must not leak the slot.
    assert predict(client, {"inputs": {"values": []}}).status_code == 422
    assert predict(client, {"inputs": {"values": [1]}}).status_code == 200


def test_parallel_predictions(client):
    serve_custom(client)
    codes = []

    def run():
        codes.append(predict(client, {"inputs": {"values": [1, 2]}}).status_code)

    threads = [threading.Thread(target=run) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert codes == [200] * 6


def test_non_finite_output_is_500(client):
    serve_custom(client)
    (version_id,) = model_cache.keys()
    model_cache.get(version_id).predict = lambda payload: {
        "sum": float("nan"), "mean": 0.0, "label": "low"}

    response = predict(client, {"inputs": {"values": [1]}})

    assert response.status_code == 500


# ---------- in-flight predictions and replacement deployments ----------

def test_inflight_prediction_never_uses_replacement_adapter(client):
    serve_custom(client)
    (version_id,) = model_cache.keys()
    old = model_cache.get(version_id)
    old_predict = old.predict
    replacement_calls = []

    def replace_deployment_then_predict(payload):
        assert client.post("/models/m/versions/v1/undeploy").status_code == 200
        assert deploy(client).json()["status"] == "running"
        new = model_cache.get(version_id)
        new_predict = new.predict
        new.predict = lambda p: (replacement_calls.append(p), new_predict(p))[1]
        return old_predict(payload)  # the old adapter was closed by the undeploy

    old.predict = replace_deployment_then_predict

    response = predict(client, {"inputs": {"values": [1]}})

    assert response.status_code == 503
    assert replacement_calls == []
    assert model_cache.get(version_id) is not old
    assert len(client.get("/deployments").json()) == 1


def test_closed_sklearn_adapter_fails_instead_of_returning_partial_output(client, trained):
    serve_sklearn(client, trained)
    (version_id,) = model_cache.keys()
    adapter = model_cache.get(version_id)
    adapter.close()

    with pytest.raises(RuntimeError):
        adapter.predict({"features": trained["sample"]})


def test_closed_custom_adapter_fails(client):
    serve_custom(client)
    (version_id,) = model_cache.keys()
    adapter = model_cache.get(version_id)
    adapter.close()

    with pytest.raises(RuntimeError):
        adapter.predict({"values": [1]})


# ---------- stored schemas that cannot be evaluated ----------

@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "http://127.0.0.1:1/schema.json"},
        {"properties": {"values": {"$ref": "#/$defs/missing"}}},
    ],
)
def test_unevaluable_stored_schema_is_controlled_500_without_network(client, db_session_factory, monkeypatch, schema):
    serve_custom(client)
    with db_session_factory() as db:  # legacy row written before reference checks existed
        db.execute(text("UPDATE model_versions SET input_schema = CAST(:s AS json)"),
                   {"s": json.dumps(schema)})
        db.commit()
    connections = []
    real_connect = socket.socket.connect

    def spy(self, address):
        connections.append(address)
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", spy)

    response = predict(client, {"inputs": {"values": [1]}})

    assert response.status_code == 500
    assert "could not be evaluated" in response.json()["detail"]
    assert ("127.0.0.1", 1) not in connections
