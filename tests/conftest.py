"""Test fixtures: isolated PostgreSQL test database and temp artifact storage.

The development database is never used. The test database name is derived
from DATABASE_URL (or TEST_DATABASE_URL) and must end with "_test"; it is
created on demand and migrated with Alembic.
"""
import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _test_database_url():
    explicit = os.getenv("TEST_DATABASE_URL")
    if explicit:
        url = make_url(explicit)
    else:
        dev_url = make_url(os.environ["DATABASE_URL"])
        url = dev_url.set(database=f"{dev_url.database}_test")

    assert url.database.endswith("_test"), (
        "Refusing to run tests against a non-test database"
    )
    return url


@pytest.fixture(scope="session")
def test_engine():
    url = _test_database_url()

    admin_engine = create_engine(
        url.set(database="postgres"),
        isolation_level="AUTOCOMMIT"
    )
    with admin_engine.connect() as connection:
        exists = connection.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :name"),
            {"name": url.database}
        ).scalar()
        if not exists:
            connection.execute(text(f'CREATE DATABASE "{url.database}"'))
    admin_engine.dispose()

    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option(
        "sqlalchemy.url",
        url.render_as_string(hide_password=False).replace("%", "%%")
    )
    command.upgrade(config, "head")

    engine = create_engine(url)
    yield engine
    engine.dispose()


@pytest.fixture()
def db_session_factory(test_engine):
    with test_engine.begin() as connection:
        connection.execute(
            text(
                "TRUNCATE inference_logs, model_versions, models RESTART IDENTITY CASCADE"
            )
        )
    return sessionmaker(
        bind=test_engine,
        autoflush=False,
        expire_on_commit=False
    )


@pytest.fixture(autouse=True)
def clean_model_cache():
    from app.serving.cache import model_cache

    model_cache.clear()
    yield
    model_cache.clear()


@pytest.fixture()
def artifact_dir(tmp_path, monkeypatch):
    directory = tmp_path / "artifacts"
    directory.mkdir()
    monkeypatch.setattr("app.storage.local.ARTIFACT_DIR", directory)
    return directory


@pytest.fixture()
def client(db_session_factory, artifact_dir):
    from app.database import get_db
    from app.main import app

    def override_get_db():
        db = db_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.state.session_factory = db_session_factory
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    del app.state.session_factory
