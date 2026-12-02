# Architecture Decisions

## 1. Architecture and Technology Stack

**Decision:** Build a modular monolith using Python 3.11, FastAPI, PostgreSQL, SQLAlchemy, Alembic, and Docker Compose.

The application is organized into routers, schemas, services, database models, model-serving components, and artifact storage.

**Rationale:** A modular monolith provides clear separation of responsibilities without introducing distributed-system complexity. FastAPI provides request validation and interactive API documentation, while PostgreSQL provides transactional consistency and durable metadata storage.

**Alternative considered:** Separate services for registration, deployment, inference, and monitoring.

**Trade-off:** The components cannot be scaled independently, but the architecture is easier to develop, test, deploy, and maintain within the assignment's scope.

## 2. Model Registry and Artifact Storage

**Decision:** Store model metadata in PostgreSQL and binary artifacts on the local filesystem using generated UUID filenames.

Each model can have multiple versions, with independent framework information, input/output schemas, and deployment state.

**Rationale:** Model artifacts and relational metadata have different storage requirements. Keeping large binary files outside the database simplifies artifact handling and avoids unnecessary database growth.

Artifact handling includes size limits, framework-specific checks, safe path resolution, and cleanup after confirmed registration failures.

**Trade-off:** Database transactions and filesystem operations are not atomic together. An interrupted operation or uncertain commit outcome may leave orphaned artifacts.

**Production improvement:** Object storage, artifact checksums, signed uploads, and periodic reconciliation between metadata and stored artifacts.

## 3. Model Formats and Adapter Design

**Decision:** Support scikit-learn Pickle, ONNX, and allowlisted custom Python models through a common adapter interface.

Each adapter is responsible for loading a model, executing predictions, and releasing resources.

**Rationale:** Framework-specific behavior is isolated from deployment and inference logic. Additional model formats can be introduced without redesigning the API.

Custom models are registered through JSON specifications referencing allowlisted classes rather than arbitrary uploaded Python code.

**Trade-off:** The adapter interface provides a common abstraction but does not support every possible framework-specific input and output structure.

The ONNX adapter supports a single float32 feature tensor with shape `[1, n]` and returns the first element of the first output as `prediction`.

Pickle artifacts must come from trusted sources because deserialization can execute arbitrary code.

## 4. Model Loading Strategy

**Decision:** Use eager loading during deployment and maintain loaded models in an in-process cache indexed by model version.

A deployment becomes running only after its model has loaded successfully. Failed loads are recorded without affecting other deployed versions.

On application startup, previously running deployments are restored from persistent artifacts. Interrupted or unsuccessful deployments are reconciled.

**Alternatives considered:**

- Lazy loading on the first prediction request.
- Hybrid loading with cache eviction.

**Rationale:** Eager loading provides explicit deployment readiness and avoids unpredictable first-request latency.

**Trade-off:** Deployment takes longer, and loaded models consume memory even when idle. The cache has no automatic eviction or memory budget.

**Production improvement:** Memory-aware caching, configurable eviction, and dedicated model-serving workers.

## 5. Deployment Lifecycle and Consistency

**Decision:** Persist deployment state in PostgreSQL and coordinate lifecycle operations with database row locks and an in-process lifecycle lock.

The deployment process has three phases:

1. Record the deployment as deploying.
2. Load the model outside the database lock.
3. Promote the deployment to running and update the cache.

A partial unique database index prevents multiple active deployments for the same version.

Lifecycle operations synchronize cache updates to prevent concurrent deploy, undeploy, and failure-handling operations from incorrectly replacing or removing adapters.

Inference requests retain their original adapter identity and do not switch to a replacement model during execution.

**Trade-off:** PostgreSQL and the in-memory cache are not a single atomic transactional system. The synchronization mechanism is designed for one API process, and transient inconsistencies may still be visible to readers.

**Production improvement:** Dedicated serving workers, distributed lifecycle coordination, explicit readiness probes, and reconciliation of desired and actual deployment state.

## 6. Inference and Validation

**Decision:** Provide synchronous single and batch inference through a shared inference service.

Requests are validated against the registered model's input schema. Outputs are validated before being returned to the client.

JSON Schema references are restricted to supported local references, and runtime validation does not retrieve remote schemas.

**Rationale:** Sharing the inference path reduces duplication and ensures consistent validation, routing, error handling, and monitoring.

Batch requests select one model version for the entire batch and support up to 100 inputs. Batch processing is all-or-nothing.

**Trade-off:** Predictions execute synchronously, and batches are processed sequentially rather than through framework-specific vectorized execution.

**Production improvement:** Vectorized inference, asynchronous jobs, request deadlines, and workload-specific execution strategies.

## 7. Traffic Routing, Canary Deployment, and Rollback

**Decision:** Persist weighted routing configurations in PostgreSQL and select model versions using weighted random sampling.

Version selection follows this priority:

1. Explicitly requested version.
2. Configured weighted routing.
3. Latest running version when no routing configuration exists.

Routing weights must total 100, and versions receiving positive traffic must be available when the configuration is updated.

If a configured version becomes unavailable, its traffic is redistributed proportionally among the remaining available versions. If no eligible version remains, the request returns HTTP 503.

Versions receiving traffic cannot be undeployed or deleted until their routing weight is removed.

**Canary deployment:** Deploy the new version alongside the existing version and gradually increase its traffic weight, for example from 0% to 10%.

**Rollback:** Restore the previous routing weights. The change applies to subsequent requests without reloading the existing model.

**Trade-off:** Weighted random routing provides approximate traffic distribution rather than exact request counts. There is no user-level stickiness, automatic rollout, or automatic rollback.

## 8. Scaling and Backpressure

**Decision:** Represent replicas, CPU, and memory as deployment metadata while keeping execution within a single API process.

A process-wide semaphore permits up to eight concurrent inference requests. Additional requests receive HTTP 429 instead of entering an unbounded queue.

The platform also limits batch size to 100 inputs and artifact uploads to 100 MB.

**Rationale:** These mechanisms demonstrate scaling configuration and basic overload protection without introducing orchestration infrastructure beyond the assignment's scope.

**Trade-off:** Replica counts and resource settings are simulated. Increasing replicas does not create additional model instances or enforce CPU and memory limits.

There is no inference queue, execution timeout, autoscaling, or per-client rate limiting.

**Production improvement:** Dedicated worker processes or containers, bounded queues, resource enforcement, autoscaling, and load-aware request scheduling.

## 9. Model Isolation and Security

**Decision:** Execute models within the API process and explicitly restrict the platform to trusted artifacts and controlled environments.

Custom Python implementations are allowlisted, artifact paths are validated, and external JSON Schema retrieval is disabled.

**Rationale:** Full model isolation would require additional execution infrastructure and operational complexity.

**Trade-off:** Models share process resources. A malicious, crashing, or resource-intensive model can affect the entire service.

The platform does not provide authentication, authorization, TLS termination, or enforced model resource isolation.

**Production improvement:** Sandboxed execution, container-level resource limits, authentication, artifact signing, and safer serialization formats.

## 10. Monitoring and Observability

**Decision:** Store inference request logs in PostgreSQL and calculate metrics on demand.

Collected metrics include:

- Request and successful prediction counts.
- Throughput and error rate.
- Latency percentiles: p50, p95, and p99.
- Confidence distribution.
- Per-version performance statistics.

A batch counts as one request, while its successful inputs contribute individually to the prediction count.

Latency and confidence statistics are calculated from successful requests. Throughput is calculated over the selected time window.

Raw inputs are not stored. A SHA-256 input hash is recorded instead, although low-entropy inputs may still be susceptible to guessing.

Logging is best effort: a monitoring failure does not invalidate a successful prediction.

**Trade-off:** Synchronous database logging adds request overhead. On-demand aggregation becomes more expensive as the log table grows, and no retention policy is implemented.

**Production improvement:** Asynchronous logging, metrics retention, pre-aggregation, Prometheus integration, dashboards, alerting, and drift detection.

## 11. Deployment Infrastructure

**Decision:** Use Docker Compose with one FastAPI container and one PostgreSQL container.

Database metadata and model artifacts are persisted in separate named volumes. Database migrations run during application startup, and the API runs as a non-root user with one worker.

The health endpoint verifies database connectivity and returns HTTP 503 when the database is unavailable. It does not guarantee that every deployed model is ready.

**Rationale:** Docker Compose provides a reproducible environment with minimal setup requirements.

**Trade-off:** The deployment is intended for local development and evaluation rather than high availability.

Multiple API workers would require a different model-loading and lifecycle coordination strategy because the cache and concurrency controls are process-local.

## 12. What I Would Do Differently for Production

Given additional time and production requirements, I would prioritize:

1. **Model isolation:** Execute models in dedicated workers or containers with enforced resource limits and timeouts.
2. **Security:** Introduce authentication, authorization, artifact verification, and safer serialization.
3. **Distributed serving:** Support multiple workers and coordinated deployment state.
4. **Deployment automation:** Add progressive rollouts, readiness gates, and automatic rollback based on performance metrics.
5. **Storage reliability:** Move artifacts to object storage and introduce reconciliation and cleanup processes.
6. **Observability:** Introduce asynchronous metrics collection, retention, dashboards, alerting, and drift detection.
7. **Performance:** Benchmark inference workloads and introduce vectorized batching and load-aware scheduling.

The primary architectural trade-off throughout this assignment was choosing a functional, understandable, and testable platform over premature production-scale complexity.