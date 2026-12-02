import json
import pickle
import threading

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from skl2onnx import to_onnx
import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.serving.cache import model_cache
from app.services import deployments as deployment_service
from app.services.deployments import reconcile_deployments

SCHEMA = {"type": "object"}


@pytest.fixture(scope="module")
def trained():
    X, y = make_classification(n_samples=100, n_features=4, random_state=0)
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    onnx_model = to_onnx(model, X[:1].astype(np.float32), target_opset=17,
                         options={id(model): {"zipmap": False}})
    return {
        "pickle": pickle.dumps(model),
        "onnx": onnx_model.SerializeToString(),
        "sample": [float(v) for v in X[0]],
        "label": int(model.predict(X[:1])[0]),
    }


def register(client, name, version, framework, data, filename):
    response = client.post(
        f"/models/{name}/versions",
        files={"artifact": (filename, data)},
        data={
            "metadata": json.dumps(
                {
                    "version": version,
                    "framework": framework,
                    "input_schema": SCHEMA,
                    "output_schema": SCHEMA,
                }
            )
        },
    )
    assert response.status_code == 201, response.text


def custom_spec(**spec):
    return json.dumps(
        spec or {"class": "threshold_model", "params": {"threshold": 0.5}}
    ).encode()


def deploy(client, name="m", version="v1", **body):
    return client.post(f"/models/{name}/versions/{version}/deploy", json=body or None)


def version_status(client, name="m"):
    return {v["version"]: v["status"] for v in client.get(f"/models/{name}/versions").json()}


def db_value(factory, sql):
    with factory() as db:
        return db.execute(text(sql)).scalar()


# ---------- deploy + load ----------

def test_deploy_sklearn(client, trained):
    register(client, "m", "v1", "sklearn", trained["pickle"], "m.pkl")

    response = deploy(client, replicas=2, cpu_millicores=250, memory_mb=256)

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "running"
    assert (body["replicas"], body["cpu_millicores"], body["memory_mb"]) == (2, 250, 256)
    assert body["model_name"] == "m" and body["framework"] == "sklearn"
    assert version_status(client) == {"v1": "deployed"}

    (version_id,) = model_cache.keys()
    result = model_cache.get(version_id).predict({"features": trained["sample"]})
    assert result["prediction"] == trained["label"]
    assert 0.5 <= result["confidence"] <= 1.0


def test_deploy_onnx(client, trained):
    register(client, "m", "v1", "onnx", trained["onnx"], "m.onnx")

    assert deploy(client).json()["status"] == "running"

    (version_id,) = model_cache.keys()
    result = model_cache.get(version_id).predict({"features": trained["sample"]})
    assert result["prediction"] == trained["label"]


def test_deploy_custom_allowlisted(client):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")

    assert deploy(client).json()["status"] == "running"

    (version_id,) = model_cache.keys()
    out = model_cache.get(version_id).predict({"values": [0.9, 0.8]})
    assert out["label"] == "high"


def test_custom_spec_must_be_allowlisted(client, artifact_dir):
    for data in (
        custom_spec(**{"class": "os.system"}),
        b"not json",
        custom_spec(**{"class": "threshold_model", "code": "print(1)"}),
    ):
        response = client.post(
            "/models/m/versions",
            files={"artifact": ("spec.json", data)},
            data={"metadata": json.dumps({
                "version": "v1", "framework": "custom",
                "input_schema": SCHEMA, "output_schema": SCHEMA})},
        )
        assert response.status_code == 400
    assert list(artifact_dir.iterdir()) == []


def test_default_deploy_body(client):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")

    body = deploy(client).json()

    assert (body["replicas"], body["cpu_millicores"], body["memory_mb"]) == (1, 500, 512)


@pytest.mark.parametrize(
    "body",
    [{"replicas": 0}, {"replicas": 11}, {"cpu_millicores": 0},
     {"memory_mb": -1}, {"unknown": 1}],
)
def test_deploy_validation(client, body):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    assert deploy(client, **body).status_code == 422


def test_deploy_unknown_version(client):
    assert deploy(client, "nope", "v1").status_code == 404


# ---------- failures ----------

def test_failed_load_marks_failed_and_releases_version(client, artifact_dir, trained):
    # Passes the cheap registration header check but cannot be unpickled.
    register(client, "m", "v1", "sklearn", b"\x80\x04garbage", "m.pkl")

    response = deploy(client)

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "failed"
    assert body["error_message"]
    assert version_status(client) == {"v1": "registered"}
    assert model_cache.keys() == []
    assert client.get("/deployments").json() == []
    assert [d["status"] for d in client.get("/deployments?active_only=false").json()] == ["failed"]

    # A failed deployment does not block a later retry.
    assert deploy(client).json()["status"] == "failed"


def test_failed_onnx_load(client):
    from onnx import helper

    graph = helper.make_graph([], "empty", [], [])  # parses, but invalid to run
    data = helper.make_model(graph).SerializeToString()
    register(client, "m", "v1", "onnx", data, "m.onnx")

    assert deploy(client).json()["status"] == "failed"


def test_missing_artifact_fails_deployment(client, artifact_dir):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    for path in artifact_dir.iterdir():
        path.unlink()

    body = deploy(client).json()

    assert body["status"] == "failed"
    assert version_status(client) == {"v1": "registered"}


# ---------- duplicates and concurrency ----------

def test_duplicate_deployment_rejected(client):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    assert deploy(client).status_code == 201

    assert deploy(client).status_code == 409
    assert len(client.get("/deployments").json()) == 1


def test_concurrent_deploys_only_one_succeeds(client):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    codes = []

    def run():
        codes.append(deploy(client).status_code)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(codes) == [201, 409, 409, 409]
    assert len(client.get("/deployments").json()) == 1
    assert len(model_cache.keys()) == 1


def test_concurrent_undeploy_only_one_succeeds(client):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    deploy(client)
    codes = []

    def run():
        codes.append(client.post("/models/m/versions/v1/undeploy").status_code)

    threads = [threading.Thread(target=run) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(codes) == [200, 409, 409]
    assert model_cache.keys() == []


# ---------- undeploy / scale / list ----------

def test_undeploy_and_redeploy(client):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    deploy(client)

    response = client.post("/models/m/versions/v1/undeploy")

    assert response.status_code == 200
    assert response.json()["status"] == "stopped"
    assert response.json()["stopped_at"] is not None
    assert version_status(client) == {"v1": "registered"}
    assert model_cache.keys() == []
    assert client.get("/deployments").json() == []

    assert deploy(client).json()["status"] == "running"
    assert len(client.get("/deployments?active_only=false").json()) == 2


def test_undeploy_not_deployed(client):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")

    assert client.post("/models/m/versions/v1/undeploy").status_code == 409
    assert client.post("/models/m/versions/v9/undeploy").status_code == 404


def test_scale(client):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    deploy(client)

    response = client.post("/models/m/versions/v1/scale", json={"replicas": 5})

    assert response.status_code == 200
    assert response.json()["replicas"] == 5
    assert client.get("/deployments").json()[0]["replicas"] == 5


def test_scale_rejections(client):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")

    assert client.post("/models/m/versions/v1/scale", json={"replicas": 2}).status_code == 409
    deploy(client)
    assert client.post("/models/m/versions/v1/scale", json={"replicas": 0}).status_code == 422
    assert client.post("/models/m/versions/v1/scale", json={"replicas": 99}).status_code == 422
    assert client.post("/models/m/versions/v9/scale", json={"replicas": 2}).status_code == 404


def test_list_active_deployments(client):
    for v in ("v1", "v2", "v3"):
        register(client, "m", v, "custom", custom_spec(), "spec.json")
    deploy(client, version="v1")
    deploy(client, version="v2")
    client.post("/models/m/versions/v2/undeploy")

    active = client.get("/deployments").json()

    assert [d["version"] for d in active] == ["v1"]
    assert client.get("/deployments?limit=0").status_code == 422


# ---------- deletion restrictions ----------

def test_cannot_delete_active_version_then_can_after_undeploy(client, artifact_dir):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    deploy(client)

    assert client.delete("/models/m/versions/v1").status_code == 409
    assert len(list(artifact_dir.iterdir())) == 1

    client.post("/models/m/versions/v1/undeploy")
    assert client.delete("/models/m/versions/v1").status_code == 204
    # Deployment history is removed with the version (ON DELETE CASCADE).
    assert client.get("/deployments?active_only=false").json() == []


def test_cannot_delete_when_active_deployment_but_status_drifted(client, db_session_factory):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    deploy(client)
    with db_session_factory() as db:
        db.execute(text("UPDATE model_versions SET status = 'registered'"))
        db.commit()

    assert client.delete("/models/m/versions/v1").status_code == 409


# ---------- consistency / DB guard ----------

def test_database_rejects_second_active_deployment(client, db_session_factory):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    deploy(client)

    with pytest.raises(Exception):
        with db_session_factory() as db:
            db.execute(text(
                "INSERT INTO deployments (model_version_id, status, replicas,"
                " cpu_millicores, memory_mb) SELECT model_version_id, 'running',"
                " 1, 1, 1 FROM deployments"
            ))
            db.commit()


def test_failed_finalize_commit_marks_failed(client, monkeypatch, db_session_factory):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    calls = {"n": 0}
    real_commit = Session.commit

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 2:  # phase 3 commit
            raise RuntimeError("db down")
        return real_commit(self)

    monkeypatch.setattr(Session, "commit", flaky)

    assert deploy(client).status_code == 500
    monkeypatch.undo()

    assert model_cache.keys() == []
    assert version_status(client) == {"v1": "registered"}
    assert [d["status"] for d in client.get("/deployments?active_only=false").json()] == ["failed"]


# ---------- restart recovery ----------

def test_restart_restores_running_deployments(client, db_session_factory, trained):
    register(client, "m", "v1", "sklearn", trained["pickle"], "m.pkl")
    register(client, "m", "v2", "onnx", trained["onnx"], "m.onnx")
    register(client, "m", "v3", "custom", custom_spec(), "spec.json")
    for v in ("v1", "v2", "v3"):
        deploy(client, version=v)
    client.post("/models/m/versions/v3/undeploy")
    assert len(model_cache.keys()) == 2

    model_cache.clear()  # simulate process restart
    summary = reconcile_deployments(db_session_factory)

    assert summary == {"restored": 2, "failed": 0}
    assert len(model_cache.keys()) == 2
    assert version_status(client) == {"v1": "deployed", "v2": "deployed", "v3": "registered"}


def test_restart_fails_unloadable_and_interrupted(client, db_session_factory, artifact_dir):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    register(client, "m", "v2", "custom", custom_spec(), "spec.json")
    deploy(client, version="v1")
    deploy(client, version="v2")

    # v1: artifact lost; v2: deploy was interrupted (stuck 'deploying').
    with db_session_factory() as db:
        db.execute(text(
            "UPDATE deployments SET status = 'deploying' WHERE model_version_id ="
            " (SELECT id FROM model_versions WHERE version = 'v2')"))
        db.commit()
    name = db_value(db_session_factory,
                    "SELECT artifact_path FROM model_versions WHERE version = 'v1'")
    (artifact_dir / name).unlink()
    model_cache.clear()

    summary = reconcile_deployments(db_session_factory)

    assert summary == {"restored": 0, "failed": 2}
    assert version_status(client) == {"v1": "registered", "v2": "registered"}
    assert model_cache.keys() == []
    statuses = {d["version"]: d for d in client.get("/deployments?active_only=false").json()}
    assert statuses["v1"]["status"] == statuses["v2"]["status"] == "failed"
    assert "Interrupted" in statuses["v2"]["error_message"]
    assert client.get("/deployments").json() == []


def test_startup_lifespan_runs_reconciliation(client, db_session_factory):
    from fastapi.testclient import TestClient
    from app.main import app

    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    deploy(client)
    model_cache.clear()

    with TestClient(app):  # new startup uses app.state.session_factory
        assert len(model_cache.keys()) == 1

    assert model_cache.keys() == []  # shutdown clears the cache


# ---------- lifecycle / cache consistency (deterministic, event-driven) ----------

def run_in_thread(results, key, function):
    thread = threading.Thread(target=lambda: results.__setitem__(key, function()))
    thread.start()
    return thread


def test_late_failure_of_old_deployment_does_not_evict_new_adapter(client, db_session_factory):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    first = deploy(client).json()
    client.post("/models/m/versions/v1/undeploy")
    assert deploy(client).json()["status"] == "running"
    (version_id,) = model_cache.keys()
    adapter = model_cache.get(version_id)

    with db_session_factory() as db:  # e.g. a slow load of the first deployment failing late
        deployment_service._mark_failed(db, model_cache, first["id"], "late failure")

    assert model_cache.get(version_id) is adapter
    statuses = [d["status"] for d in client.get("/deployments?active_only=false").json()]
    assert statuses == ["stopped", "running"]
    assert version_status(client) == {"v1": "deployed"}


def test_undeploy_waits_for_promote_and_cache_update(client, monkeypatch):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    reached, release = threading.Event(), threading.Event()
    real_put = model_cache.put

    def paused_put(version_id, adapter):
        reached.set()  # the database already says 'running' here
        assert release.wait(10)
        real_put(version_id, adapter)

    monkeypatch.setattr(model_cache, "put", paused_put)
    results = {}

    deploying = run_in_thread(results, "deploy", lambda: deploy(client).status_code)
    assert reached.wait(10)
    undeploying = run_in_thread(
        results, "undeploy", lambda: client.post("/models/m/versions/v1/undeploy").status_code
    )
    undeploying.join(timeout=0.5)
    assert undeploying.is_alive()  # blocked until the cache update is done

    release.set()
    deploying.join(10)
    undeploying.join(10)

    assert results == {"deploy": 201, "undeploy": 200}
    assert model_cache.keys() == []  # no stale adapter for a stopped deployment
    assert client.get("/deployments").json() == []
    assert version_status(client) == {"v1": "registered"}


def test_redeploy_waits_for_previous_undeploy_cache_removal(client, monkeypatch):
    register(client, "m", "v1", "custom", custom_spec(), "spec.json")
    deploy(client)
    reached, release = threading.Event(), threading.Event()
    real_remove = model_cache.remove

    def paused_remove(version_id):
        reached.set()  # the database already says 'stopped' here
        assert release.wait(10)
        real_remove(version_id)

    monkeypatch.setattr(model_cache, "remove", paused_remove)
    results = {}

    undeploying = run_in_thread(
        results, "undeploy", lambda: client.post("/models/m/versions/v1/undeploy").status_code
    )
    assert reached.wait(10)
    redeploying = run_in_thread(results, "deploy", lambda: deploy(client).status_code)
    redeploying.join(timeout=0.5)
    assert redeploying.is_alive()  # cannot publish its adapter before the removal

    release.set()
    undeploying.join(10)
    redeploying.join(10)

    assert results == {"undeploy": 200, "deploy": 201}
    (version_id,) = model_cache.keys()  # the new adapter survived
    assert model_cache.get(version_id).predict({"values": [1]})["label"] == "high"
    assert [d["status"] for d in client.get("/deployments").json()] == ["running"]
