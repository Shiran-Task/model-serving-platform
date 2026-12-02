# Model Serving Platform

FastAPI service to register, deploy, route traffic to, and monitor ML models.
PostgreSQL stores metadata and logs; model files are stored on disk.

## Supported model formats

| `framework` | Artifact file | Loaded with |
|---|---|---|
| `sklearn` | `.pkl` (pickle, **trusted files only**) | `pickle` |
| `onnx` | `.onnx` | ONNX Runtime (CPU) |
| `custom` | `.json` spec naming an allowlisted Python class | classes in `app/serving/custom_models.py` |

The ONNX adapter is deliberately limited: it feeds `features` as one float32 `[1, n]`
tensor to the first input and returns the first element of the first output as
`prediction` (no probabilities or `confidence`). Registered JSON Schemas may only
use local `#/...` references. Uploaded Python code is never imported. Replicas, CPU and memory are
**simulated** (stored, not enforced), and models run inside the API process.
See `DECISIONS.md` for details and limitations.

## Run with Docker

```
cp .env.example .env      # then set POSTGRES_PASSWORD (use a URL-safe value)
docker compose up --build
```

- API: http://127.0.0.1:8000 (interactive docs at `/docs`; `/health` returns 503 when
  the database is unreachable).
  Host ports can be changed with `API_PORT` and `DB_PORT` in `.env`.
- On start the API container waits for a healthy database, runs
  `alembic upgrade head`, then starts Uvicorn with **one worker** (the loaded-model
  cache is per process).
- Volumes: `postgres_data` (database) and `artifacts_data` (uploaded model files,
  `/data/artifacts`). `docker compose down` keeps them; `docker compose down -v`
  deletes them.
- After a restart, running deployments are reloaded from the stored files.
- The Docker volume and the host `artifacts/` folder are separate. Files
  uploaded while running on the host are not visible inside Docker.

## Step-by-step example

The commands use `curl` in a POSIX shell (Git Bash, WSL, macOS, Linux).

**1. Get the sample models.** The image generates them at build time:

```
docker compose cp api:/app/sample_models/. ./sample_models
echo '{"class":"threshold_model","params":{"threshold":0.5}}' > custom_spec.json
```

(Without Docker, generate them locally: see "Run locally".)

**2. Register versions** (`POST /models/{name}/versions`; metadata is JSON with
JSON Schemas for the model's input and output):

```
SCHEMA='"input_schema":{"type":"object","properties":{"features":{"type":"array","items":{"type":"number"},"minItems":10,"maxItems":10}},"required":["features"]},"output_schema":{"type":"object","required":["prediction","confidence"]}'

curl -X POST http://127.0.0.1:8000/models/classifier/versions \
  -F "artifact=@sample_models/classifier_v1.pkl" \
  -F "metadata={\"version\":\"v1\",\"framework\":\"sklearn\",$SCHEMA}"
curl -X POST http://127.0.0.1:8000/models/classifier/versions \
  -F "artifact=@sample_models/classifier_v2.pkl" \
  -F "metadata={\"version\":\"v2\",\"framework\":\"sklearn\",$SCHEMA}"

# ONNX regression model (5 features)
curl -X POST http://127.0.0.1:8000/models/regressor/versions \
  -F "artifact=@sample_models/regression_v1.onnx" \
  -F 'metadata={"version":"v1","framework":"onnx","input_schema":{"type":"object","required":["features"]},"output_schema":{"type":"object","required":["prediction"]}}'

# Custom allowlisted model
curl -X POST http://127.0.0.1:8000/models/threshold/versions \
  -F "artifact=@custom_spec.json" \
  -F 'metadata={"version":"v1","framework":"custom","input_schema":{"type":"object","required":["values"]},"output_schema":{"type":"object","required":["label"]}}'
```

List with `GET /models` and `GET /models/classifier/versions`; download a file
with `GET /models/classifier/versions/v1/download`.

**3. Deploy** (the model is loaded and checked before the deployment is
`running`; the body is optional):

```
curl -X POST http://127.0.0.1:8000/models/classifier/versions/v1/deploy \
  -H 'content-type: application/json' -d '{"replicas":2,"cpu_millicores":500,"memory_mb":512}'
curl -X POST http://127.0.0.1:8000/models/classifier/versions/v2/deploy
curl -X POST http://127.0.0.1:8000/models/regressor/versions/v1/deploy
curl -X POST http://127.0.0.1:8000/models/threshold/versions/v1/deploy
curl http://127.0.0.1:8000/deployments
```

**4. Scale** (simulated replicas, 1-10):

```
curl -X POST http://127.0.0.1:8000/models/classifier/versions/v1/scale \
  -H 'content-type: application/json' -d '{"replicas":4}'
```

**5. Predict.** Without `version`, routing decides (or the latest running
version if no routing is set):

```
curl -X POST http://127.0.0.1:8000/predict/classifier \
  -H 'content-type: application/json' \
  -d '{"inputs":{"features":[0.1,0.5,0.3,0.8,0.2,0.7,0.4,0.6,0.9,0.1]}}'

# explicit version overrides routing
curl -X POST http://127.0.0.1:8000/predict/classifier \
  -H 'content-type: application/json' \
  -d '{"version":"v1","inputs":{"features":[0.1,0.5,0.3,0.8,0.2,0.7,0.4,0.6,0.9,0.1]}}'

# batch: up to 100 inputs, all on one version
curl -X POST http://127.0.0.1:8000/predict/classifier/batch \
  -H 'content-type: application/json' \
  -d '{"inputs":[{"features":[0.1,0.5,0.3,0.8,0.2,0.7,0.4,0.6,0.9,0.1]},{"features":[0,0,0,0,0,0,0,0,0,0]}]}'

curl -X POST http://127.0.0.1:8000/predict/regressor \
  -H 'content-type: application/json' -d '{"inputs":{"features":[1,2,3,4,5]}}'
curl -X POST http://127.0.0.1:8000/predict/threshold \
  -H 'content-type: application/json' -d '{"inputs":{"values":[0.9,0.8]}}'
```

Responses contain `request_id`, `model`, `version`, `outputs` and `latency_ms`.
Single classifier predictions also return a top-level `confidence`; in a batch,
each item in `outputs` carries its own `confidence`.

**6. Canary rollout and rollback** (weights are percentages that total 100;
versions with a weight must be running):

```
curl -X PUT http://127.0.0.1:8000/models/classifier/routing \
  -H 'content-type: application/json' \
  -d '{"routes":[{"version":"v1","weight":90},{"version":"v2","weight":10}]}'
# rollback: send all traffic back to v1
curl -X PUT http://127.0.0.1:8000/models/classifier/routing \
  -H 'content-type: application/json' \
  -d '{"routes":[{"version":"v1","weight":100},{"version":"v2","weight":0}]}'
curl http://127.0.0.1:8000/models/classifier/routing
```

**7. Metrics** (period such as `30m`, `1h`, `7d`; max `30d`):

```
curl "http://127.0.0.1:8000/models/classifier/metrics?period=1h"
```

A batch counts as one request; see `app/services/metrics.py` for the counting rules.

**8. Clean up.** A version with routing weight must be drained (weight 0) before
it can be undeployed, and must be undeployed before it can be deleted:

```
curl -X POST http://127.0.0.1:8000/models/classifier/versions/v2/undeploy
curl -X DELETE http://127.0.0.1:8000/models/classifier/versions/v2
```

## Run locally (without the API container)

Requires Python 3.11 and Docker for PostgreSQL.

```
python -m venv .venv
.venv/Scripts/activate            # Windows (Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
cp .env.example .env              # set POSTGRES_PASSWORD and the matching DATABASE_URL
docker compose up -d db           # PostgreSQL on 127.0.0.1:5433
python sample_models/train_classifier.py   # classifier_v1.pkl
python sample_models/generate_all.py       # classifier_v2, regression pkl + onnx
python -m alembic upgrade head
python -m uvicorn app.main:app --workers 1
```

Uploaded files go to `./artifacts` (override with `ARTIFACT_DIR`).
`sample_models/README.md` describes the sample models and their JSON contracts.

## Tests

```
docker compose up -d db
python -m pytest
```

The tests need the PostgreSQL container. They create and use a separate
`<database>_test` database and a temporary artifact directory, and never touch
development data. `python -m pip check` and `python -m alembic check` should
also pass.

## Project layout

- `app/routers`, `app/services`, `app/schemas`, `app/models`: API layer, logic,
  request/response types, database tables.
- `app/serving`: model adapters, the loaded-model cache, the custom-model allowlist.
- `app/storage/local.py`: artifact files on disk.
- `alembic/`: migrations. `sample_models/`: sample models and their scripts.
- `DECISIONS.md`: design decisions and limitations. `AI_USAGE.md`: how AI tools were used.
