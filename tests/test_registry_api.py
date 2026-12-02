import json
import pickle
import socket

import pytest
from onnx import TensorProto, helper
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "features": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
        }
    },
    "required": ["features"],
}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"prediction": {"type": "number"}},
    "required": ["prediction"],
}

EXPLODED = []


def _explode():
    EXPLODED.append(True)


class Evil:
    """Unpickling this would call _explode(); registration must not."""

    def __reduce__(self):
        return (_explode, ())


def pickle_bytes(obj=None):
    # Bytes only; tests never unpickle.
    return pickle.dumps(obj if obj is not None else {"weights": [1, 2, 3]})


def onnx_bytes():
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    return helper.make_model(graph).SerializeToString()


def metadata(**overrides):
    data = {
        "version": "v1",
        "framework": "sklearn",
        "description": "test model",
        "input_schema": INPUT_SCHEMA,
        "output_schema": OUTPUT_SCHEMA,
    }
    data.update(overrides)
    return data


def upload(client, name="clf", data=None, filename="model.pkl", meta=None, raw_meta=None):
    meta = metadata() if meta is None else meta
    return client.post(
        f"/models/{name}/versions",
        files={"artifact": (filename, pickle_bytes() if data is None else data)},
        data={"metadata": raw_meta if raw_meta is not None else json.dumps(meta)},
    )


def files_in(directory):
    return sorted(p.name for p in directory.iterdir())


def count(db_session_factory, table):
    with db_session_factory() as db:
        return db.execute(text(f"SELECT count(*) FROM {table}")).scalar()


# ---------- registration ----------

def test_register_sklearn(client, artifact_dir):
    response = upload(client)

    assert response.status_code == 201
    body = response.json()
    assert body["model_name"] == "clf"
    assert body["version"] == "v1"
    assert body["framework"] == "sklearn"
    assert body["status"] == "registered"
    assert body["artifact_size_bytes"] == len(pickle_bytes())
    assert body["input_schema"] == INPUT_SCHEMA
    assert len(files_in(artifact_dir)) == 1


def test_register_onnx(client, artifact_dir):
    response = upload(
        client,
        data=onnx_bytes(),
        filename="model.onnx",
        meta=metadata(framework="onnx"),
    )

    assert response.status_code == 201
    assert response.json()["framework"] == "onnx"
    assert files_in(artifact_dir)[0].endswith(".onnx")


def test_multiple_versions_and_listing(client):
    assert upload(client, meta=metadata(version="v1")).status_code == 201
    assert upload(client, meta=metadata(version="v2")).status_code == 201
    assert upload(client, name="other", meta=metadata(version="v1")).status_code == 201

    models = client.get("/models").json()
    assert [(m["name"], m["version_count"]) for m in models] == [
        ("clf", 2),
        ("other", 1),
    ]

    versions = client.get("/models/clf/versions").json()
    assert [v["version"] for v in versions] == ["v1", "v2"]
    assert versions[0]["model_name"] == "clf"


def test_list_models_empty_and_pagination(client):
    assert client.get("/models").json() == []

    for name in ("a", "b", "c"):
        upload(client, name=name)

    page = client.get("/models", params={"limit": 1, "offset": 1}).json()
    assert [m["name"] for m in page] == ["b"]
    assert client.get("/models", params={"limit": 0}).status_code == 422
    assert client.get("/models", params={"offset": -1}).status_code == 422


def test_list_versions_unknown_model(client):
    assert client.get("/models/nope/versions").status_code == 404


# ---------- duplicates ----------

def test_duplicate_version_rejected_without_new_file(client, artifact_dir, db_session_factory):
    assert upload(client).status_code == 201
    before = files_in(artifact_dir)

    response = upload(client)

    assert response.status_code == 409
    assert files_in(artifact_dir) == before
    assert count(db_session_factory, "model_versions") == 1


# ---------- validation ----------

@pytest.mark.parametrize(
    "raw_meta",
    [
        "not json",
        "{}",
        json.dumps(metadata(version="")),
        json.dumps(metadata(version="a b")),
        json.dumps(metadata(version="../x")),
        json.dumps(metadata(framework="tensorflow")),
        json.dumps(metadata(input_schema={"type": "bogus"})),
        json.dumps(metadata(output_schema={"properties": 5})),
        json.dumps(metadata(unexpected="x")),
    ],
)
def test_invalid_metadata(client, artifact_dir, db_session_factory, raw_meta):
    response = upload(client, raw_meta=raw_meta)

    assert response.status_code == 422
    assert files_in(artifact_dir) == []
    assert count(db_session_factory, "models") == 0


def test_missing_parts(client):
    assert client.post("/models/clf/versions", data={"metadata": "{}"}).status_code == 422
    assert (
        client.post(
            "/models/clf/versions", files={"artifact": ("m.pkl", pickle_bytes())}
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    "data, filename, meta, expected",
    [
        (pickle_bytes(), "model.txt", None, 400),  # wrong extension
        (pickle_bytes(), "model.onnx", None, 400),  # extension != framework
        (b"", "model.pkl", None, 400),  # empty
        (b"plain text, not a pickle", "model.pkl", None, 400),  # bad content
        (b"not an onnx model", "model.onnx", metadata(framework="onnx"), 400),
        (b"", "model.onnx", metadata(framework="onnx"), 400),
    ],
)
def test_invalid_artifacts(
    client, artifact_dir, db_session_factory, data, filename, meta, expected
):
    response = upload(client, data=data, filename=filename, meta=meta)

    assert response.status_code == expected
    assert files_in(artifact_dir) == []
    assert count(db_session_factory, "models") == 0
    assert count(db_session_factory, "model_versions") == 0


def test_oversized_artifact(client, artifact_dir, db_session_factory, monkeypatch):
    monkeypatch.setattr("app.storage.local.MAX_ARTIFACT_SIZE", 10)
    monkeypatch.setattr("app.storage.local.CHUNK_SIZE", 4)

    response = upload(client, data=pickle_bytes())

    assert response.status_code == 413
    assert files_in(artifact_dir) == []
    assert count(db_session_factory, "models") == 0


def test_invalid_model_name(client):
    response = upload(client, name="bad name")
    assert response.status_code == 422


# ---------- path traversal ----------

@pytest.mark.parametrize(
    "filename", ["../../evil.pkl", "..\\..\\evil.pkl", "/etc/passwd.pkl"]
)
def test_upload_filename_traversal_is_harmless(client, artifact_dir, filename):
    response = upload(client, filename=filename)

    assert response.status_code == 201
    (stored,) = files_in(artifact_dir)
    assert stored.endswith(".pkl") and "evil" not in stored
    assert not (artifact_dir.parent / "evil.pkl").exists()


@pytest.mark.parametrize("name", ["..", "%2e%2e", "a%2f..%2fb", "..%5cx"])
def test_traversal_in_path_params_rejected(client, name):
    for response in (
        client.get(f"/models/{name}/versions"),
        client.get(f"/models/{name}/versions/v1/download"),
        client.delete(f"/models/{name}/versions/v1"),
    ):
        assert response.status_code in (404, 422)


def test_download_with_corrupt_stored_path_is_refused(client, db_session_factory, tmp_path):
    upload(client)
    secret = tmp_path / "secret.pkl"
    secret.write_bytes(b"secret")
    with db_session_factory() as db:
        db.execute(text("UPDATE model_versions SET artifact_path = '../secret.pkl'"))
        db.commit()

    response = client.get("/models/clf/versions/v1/download")

    assert response.status_code == 500
    assert b"secret" not in response.content


# ---------- never deserialize ----------

def test_registration_does_not_unpickle(client):
    EXPLODED.clear()

    response = upload(client, data=pickle.dumps(Evil()))

    assert response.status_code == 201
    assert EXPLODED == []


# ---------- download ----------

def test_download_roundtrip(client):
    payload = pickle_bytes({"a": 1})
    upload(client, data=payload)

    response = client.get("/models/clf/versions/v1/download")

    assert response.status_code == 200
    assert response.content == payload
    assert "clf-v1.pkl" in response.headers["content-disposition"]


def test_download_not_found(client, artifact_dir):
    upload(client)

    assert client.get("/models/nope/versions/v1/download").status_code == 404
    assert client.get("/models/clf/versions/v9/download").status_code == 404

    for path in artifact_dir.iterdir():
        path.unlink()
    assert client.get("/models/clf/versions/v1/download").status_code == 404


# ---------- deletion ----------

def test_delete_version(client, artifact_dir, db_session_factory):
    upload(client)

    response = client.delete("/models/clf/versions/v1")

    assert response.status_code == 204
    assert files_in(artifact_dir) == []
    assert count(db_session_factory, "model_versions") == 0
    assert client.get("/models/clf/versions").json() == []
    assert client.get("/models/clf/versions/v1/download").status_code == 404


def test_delete_not_found(client):
    upload(client)

    assert client.delete("/models/nope/versions/v1").status_code == 404
    assert client.delete("/models/clf/versions/v9").status_code == 404


def test_delete_deployed_rejected(client, artifact_dir, db_session_factory):
    upload(client)
    with db_session_factory() as db:
        db.execute(text("UPDATE model_versions SET status = 'deployed'"))
        db.commit()

    response = client.delete("/models/clf/versions/v1")

    assert response.status_code == 409
    assert len(files_in(artifact_dir)) == 1
    assert count(db_session_factory, "model_versions") == 1


def test_delete_succeeds_when_file_already_missing(client, artifact_dir):
    upload(client)
    for path in artifact_dir.iterdir():
        path.unlink()

    assert client.delete("/models/clf/versions/v1").status_code == 204


# ---------- failure cleanup ----------

class _FakeOrig(Exception):
    sqlstate = "23505"


def test_unique_violation_at_commit_removes_artifact(
    client, artifact_dir, db_session_factory, monkeypatch
):
    def fail(self):
        raise IntegrityError("INSERT", {}, _FakeOrig())

    monkeypatch.setattr(Session, "commit", fail)

    response = upload(client)

    assert response.status_code == 409
    assert files_in(artifact_dir) == []
    assert count(db_session_factory, "models") == 0


def test_uncertain_commit_preserves_artifact(
    client, artifact_dir, db_session_factory, monkeypatch
):
    def fail(self):
        raise OperationalError("COMMIT", {}, Exception("connection lost"))

    monkeypatch.setattr(Session, "commit", fail)

    response = upload(client)

    assert response.status_code == 500
    assert len(files_in(artifact_dir)) == 1


def test_failed_delete_commit_keeps_row_and_artifact(
    client, artifact_dir, db_session_factory, monkeypatch
):
    upload(client)

    def fail(self):
        raise OperationalError("COMMIT", {}, Exception("connection lost"))

    monkeypatch.setattr(Session, "commit", fail)

    response = client.delete("/models/clf/versions/v1")
    monkeypatch.undo()

    assert response.status_code == 500
    assert len(files_in(artifact_dir)) == 1
    assert count(db_session_factory, "model_versions") == 1


# ---------- health ----------

def test_health_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_health_is_503_when_database_is_unavailable(client):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.database import get_db
    from app.main import app

    unreachable = sessionmaker(bind=create_engine(
        "postgresql+psycopg://user:pw@127.0.0.1:1/none",
        connect_args={"connect_timeout": 1},
    ))

    def broken_db():
        db = unreachable()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = broken_db  # the client fixture clears it

    response = client.get("/health")

    assert response.status_code == 503


# ---------- JSON Schema references ----------

@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "http://127.0.0.1:1/schema.json"},
        {"$ref": "other.json"},
        {"properties": {"a": {"$ref": "#/$defs/missing"}}},
        {"$id": "http://example.com/schema"},
        {"$ref": "#"},  # reference cycle
    ],
)
def test_external_or_unresolvable_schema_references_rejected(client, artifact_dir, schema, monkeypatch):
    connections = []
    real_connect = socket.socket.connect

    def spy(self, address):
        connections.append(address)
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", spy)

    response = upload(client, meta=metadata(input_schema=schema))

    assert response.status_code == 422
    assert files_in(artifact_dir) == []
    assert ("127.0.0.1", 1) not in connections


def test_local_schema_references_are_accepted(client):
    schema = {
        "$defs": {"number": {"type": "number"}},
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/number"}},
    }

    assert upload(client, meta=metadata(input_schema=schema)).status_code == 201
