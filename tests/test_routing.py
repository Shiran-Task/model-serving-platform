import random
import threading
from collections import Counter

import pytest
from sqlalchemy import text

from app.serving.cache import model_cache

# Reuse helpers that register + deploy tiny custom models.
from test_inference import predict, serve_custom

BODY = {"inputs": {"values": [1]}}


def put(client, routes, name="m"):
    return client.put(f"/models/{name}/routing", json={"routes": routes})


def route(version, weight):
    return {"version": version, "weight": weight}


def versions_served(client, n, body=BODY):
    return Counter(predict(client, body).json()["version"] for _ in range(n))


@pytest.fixture()
def two_versions(client):
    serve_custom(client, "v1")
    serve_custom(client, "v2")


# ---------- configuration ----------

def test_get_without_config_and_default_is_latest_running(client, two_versions):
    response = client.get("/models/m/routing")

    assert response.status_code == 200
    assert response.json() == {"model_name": "m", "routes": []}
    assert versions_served(client, 5) == {"v2": 5}


def test_put_then_get_persists(client, two_versions, db_session_factory):
    response = put(client, [route("v1", 70), route("v2", 30)])

    assert response.status_code == 200
    expected = [route("v1", 70), route("v2", 30)]
    assert response.json()["routes"] == expected
    assert client.get("/models/m/routing").json()["routes"] == expected
    with db_session_factory() as db:
        assert db.execute(text("SELECT sum(weight) FROM routing_weights")).scalar() == 100


def test_put_replaces_previous_config(client, two_versions, db_session_factory):
    put(client, [route("v1", 50), route("v2", 50)])
    put(client, [route("v1", 100)])

    assert client.get("/models/m/routing").json()["routes"] == [route("v1", 100)]


def test_unknown_model_and_version(client, two_versions):
    assert client.get("/models/nope/routing").status_code == 404
    assert put(client, [route("v1", 100)], name="nope").status_code == 404
    assert put(client, [route("v1", 50), route("v9", 50)]).status_code == 404


@pytest.mark.parametrize(
    "routes",
    [
        [],
        [route("v1", 60), route("v1", 40)],  # duplicate versions
        [route("v1", -10), route("v2", 110)],  # negative weight
        [route("v1", 50), route("v2", 49)],  # total 99
        [route("v1", 60), route("v2", 41)],  # total 101
        [route("v1", 101)],
        [{"version": "v1", "weight": 50.5}, route("v2", 49.5)],
        [{"version": "v1", "weight": 100, "extra": 1}],
        [route("bad version", 100)],
    ],
)
def test_invalid_configurations(client, two_versions, routes):
    assert put(client, routes).status_code == 422
    assert client.get("/models/m/routing").json()["routes"] == []


def test_invalid_body_shape(client, two_versions):
    assert client.put("/models/m/routing", json={}).status_code == 422
    assert client.put("/models/m/routing", json={"routes": [], "x": 1}).status_code == 422


def test_weight_requires_running_ready_deployment(client, two_versions):
    # v3 is registered but never deployed.
    from test_inference import register, CUSTOM_INPUT, CUSTOM_OUTPUT
    from test_deployments import custom_spec

    register(client, "v3", "custom", custom_spec(), "s.json", CUSTOM_INPUT, CUSTOM_OUTPUT)

    assert put(client, [route("v1", 50), route("v3", 50)]).status_code == 409
    # Zero weight needs no running deployment.
    assert put(client, [route("v1", 100), route("v3", 0)]).status_code == 200

    # Running in the database but not loaded in this process -> not ready.
    model_cache.clear()
    assert put(client, [route("v1", 50), route("v2", 50)]).status_code == 409
    assert client.get("/models/m/routing").json()["routes"][0] == route("v1", 100)


# ---------- selection ----------

def test_weighted_distribution(client, two_versions):
    put(client, [route("v1", 80), route("v2", 20)])
    random.seed(1234)

    counts = versions_served(client, 300)

    assert 200 <= counts["v1"] <= 280  # expected 240
    assert counts["v1"] + counts["v2"] == 300
    assert counts["v2"] > 0


def test_zero_weight_never_served(client, two_versions):
    put(client, [route("v1", 100), route("v2", 0)])
    assert versions_served(client, 40) == {"v1": 40}

    put(client, [route("v1", 0), route("v2", 100)])
    assert versions_served(client, 40) == {"v2": 40}


def test_explicit_version_overrides_routing(client, two_versions):
    put(client, [route("v1", 100), route("v2", 0)])

    body = {**BODY, "version": "v2"}

    assert versions_served(client, 10, body) == {"v2": 10}
    batch = client.post("/predict/m/batch", json={"version": "v2", "inputs": [BODY["inputs"]] * 3})
    assert batch.json()["version"] == "v2"


def test_batch_uses_a_single_version(client, two_versions):
    put(client, [route("v1", 50), route("v2", 50)])
    random.seed(7)
    seen = set()

    for _ in range(30):
        response = client.post("/predict/m/batch", json={"inputs": [BODY["inputs"]] * 10})
        assert response.status_code == 200
        assert len(response.json()["outputs"]) == 10
        seen.add(response.json()["version"])

    assert seen == {"v1", "v2"}  # varies between requests, one per request


def test_canary_rollout_and_instant_rollback(client, two_versions):
    put(client, [route("v1", 100), route("v2", 0)])
    assert versions_served(client, 20) == {"v1": 20}

    random.seed(99)
    assert put(client, [route("v1", 90), route("v2", 10)]).status_code == 200  # canary
    assert set(versions_served(client, 200)) == {"v1", "v2"}

    assert put(client, [route("v1", 100), route("v2", 0)]).status_code == 200  # rollback
    assert versions_served(client, 50) == {"v1": 50}


def test_unavailable_version_is_skipped_then_503(client, two_versions):
    put(client, [route("v1", 50), route("v2", 50)])
    version_ids = model_cache.keys()  # [v1_id, v2_id], ascending

    model_cache.remove(version_ids[1])  # v2 lost (e.g. failed restore)
    assert versions_served(client, 30) == {"v1": 30}

    model_cache.remove(version_ids[0])
    assert predict(client, BODY).status_code == 503


def test_failed_restore_falls_back_to_remaining_version(client, two_versions, db_session_factory):
    put(client, [route("v1", 50), route("v2", 50)])
    model_cache.remove(model_cache.keys()[1])
    with db_session_factory() as db:  # v2's deployment failed after a restart
        db.execute(text(
            "UPDATE deployments SET status = 'failed' WHERE model_version_id ="
            " (SELECT id FROM model_versions WHERE version = 'v2')"))
        db.execute(text("UPDATE model_versions SET status = 'registered' WHERE version = 'v2'"))
        db.commit()

    assert versions_served(client, 20) == {"v1": 20}


# ---------- guards ----------

def test_cannot_undeploy_or_delete_version_with_weight(client, two_versions):
    put(client, [route("v1", 50), route("v2", 50)])

    assert client.post("/models/m/versions/v2/undeploy").status_code == 409
    assert client.delete("/models/m/versions/v2").status_code == 409

    put(client, [route("v1", 100), route("v2", 0)])  # drain first
    assert client.post("/models/m/versions/v2/undeploy").status_code == 200
    assert client.delete("/models/m/versions/v2").status_code == 204
    assert client.get("/models/m/routing").json()["routes"] == [route("v1", 100)]


def test_cannot_delete_version_with_weight_even_if_not_running(client, two_versions, db_session_factory):
    put(client, [route("v1", 50), route("v2", 50)])
    with db_session_factory() as db:
        db.execute(text("UPDATE deployments SET status = 'failed'"))
        db.execute(text("UPDATE model_versions SET status = 'registered'"))
        db.commit()

    assert client.delete("/models/m/versions/v2").status_code == 409


# ---------- concurrency ----------

def test_concurrent_puts_leave_consistent_config(client, two_versions, db_session_factory):
    configs = [[route("v1", 100)], [route("v1", 50), route("v2", 50)],
               [route("v2", 100)], [route("v1", 10), route("v2", 90)]]
    codes = []

    def run(routes):
        codes.append(put(client, routes).status_code)

    threads = [threading.Thread(target=run, args=(c,)) for c in configs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert codes == [200] * 4
    final = client.get("/models/m/routing").json()["routes"]
    assert sum(r["weight"] for r in final) == 100
    assert final in configs


def test_concurrent_put_and_undeploy_never_route_to_stopped_version(client, two_versions, db_session_factory):
    results = {}

    def do_put():
        results["put"] = put(client, [route("v1", 50), route("v2", 50)]).status_code

    def do_undeploy():
        results["undeploy"] = client.post("/models/m/versions/v2/undeploy").status_code

    threads = [threading.Thread(target=do_put), threading.Thread(target=do_undeploy)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Exactly one wins; the loser gets 409.
    assert sorted(results.values()) == [200, 409]
    with db_session_factory() as db:
        weighted_stopped = db.execute(text(
            "SELECT count(*) FROM routing_weights r JOIN model_versions v ON v.id = r.model_version_id"
            " WHERE r.weight > 0 AND NOT EXISTS (SELECT 1 FROM deployments d"
            " WHERE d.model_version_id = v.id AND d.status = 'running')")).scalar()
    assert weighted_stopped == 0
