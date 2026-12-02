# AI Usage

## Development Approach

I approached this assignment as an iterative, AI-assisted software engineering project. My goal was to deliver a functional, maintainable model serving platform while balancing correctness, architectural simplicity, and the assignment's time constraints.

I divided the implementation into milestones, prioritized the mandatory requirements, and used AI tools to accelerate development. Each milestone included implementation, verification, and review before proceeding to the next stage.

Rather than requesting the entire system in a single prompt, I followed a structured development process with clearly defined responsibilities, implementation boundaries, and acceptance criteria.

## Tools Used

- **ChatGPT:** Architecture planning, technical research and explanations, implementation prompt preparation, design trade-off analysis, and independent code review.
- **Claude Code:** Implementation of most application components, automated tests, database migrations, Docker configuration, documentation, and targeted fixes.
- **My role:** Project setup, initial model implementation, technical direction, scope management, evaluation of proposed solutions, manual verification, and final acceptance testing.

## How AI Assisted the Development

| Area | AI Assistance |
|---|---|
| Architecture | Evaluating architectural alternatives and defining a modular monolith |
| Model Registry | Artifact storage, metadata validation, version management, and database consistency |
| Deployment | Model adapters, lifecycle management, caching, and restart recovery |
| Inference | Input/output validation, batch predictions, and concurrency handling |
| Traffic Routing | Weighted version selection, canary deployment, and rollback |
| Monitoring | Request logging, latency percentiles, throughput, and error metrics |
| Testing | Automated integration tests, failure scenarios, and concurrency regression tests |
| Infrastructure | Docker configuration, dependency management, and database migrations |

## Development Process

I began by configuring the Python 3.11 development environment, creating the initial FastAPI application, and implementing the first scikit-learn classifier.

The remaining implementation was developed incrementally with AI assistance. I maintained a consistent architectural direction throughout the project:

- Keep the application as a modular monolith.
- Prioritize mandatory and recommended requirements.
- Reuse existing components instead of introducing unnecessary abstractions.
- Avoid additional infrastructure unless justified by the assignment.
- Preserve existing functionality and development data during changes.
- Document limitations rather than presenting simulated functionality as production-ready.

These constraints helped keep the implementation focused and manageable.

## Review Findings and Corrections

AI-generated implementations were not accepted solely on the basis of successful generation. The review process included automated tests, manual verification, and a separate static code review assisted by ChatGPT.

Several concrete issues were identified and corrected:

| Issue | Resolution |
|---|---|
| Sample tests were not discovered by pytest | Corrected test naming and verified discovery |
| Brittle classifier confidence assertion | Replaced with meaningful contract validation |
| Non-finite numeric values | Added validation and regression tests |
| Deployment/cache race conditions | Synchronized lifecycle transitions with an in-process lock |
| Late deployment failures affecting newer deployments | Added lifecycle state checks |
| Concurrent inference and undeployment | Preserved adapter identity and handled unavailable models |
| Remote JSON Schema references | Restricted references and disabled remote retrieval |
| Health endpoint ignored database availability | Added a database connectivity check |
| Implicit dependency usage | Explicitly pinned the required dependency |

One particularly valuable finding was that the JSON Schema validator could attempt to retrieve remote references. This was confirmed through testing and addressed through registration restrictions and an explicit runtime reference registry.

The concurrency findings also demonstrated why successful functional tests alone are insufficient for validating deployment lifecycle correctness.

## Challenges and Lessons Learned

The main challenges were maintaining consistency between persistent deployment state and the in-memory model cache, handling failures across database and filesystem operations, and defining realistic boundaries for scaling and model isolation.

AI assistance was especially useful for exploring failure scenarios and generating regression tests. However, the review process also demonstrated that generated code can contain subtle concurrency issues, incorrect assumptions, and incomplete validation.

I addressed these through incremental verification and targeted corrections rather than broad architectural changes.

## Verification and Results

I manually verified the initial model generation, local predictions, database connectivity, and intermediate development milestones.

The sample model verification produced:

- Classifier V2 accuracy: 91% on synthetic test data.
- Regression R²: 0.8969 on synthetic test data.
- Maximum Pickle/ONNX prediction difference: 9.068e-06 across 200 generated inputs.

The automated test suite grew alongside the implementation, covering registration, deployment, inference, routing, monitoring, validation, and failure scenarios.

Final verification:

- **179 automated tests passed**, with one dependency deprecation warning.
- **Dependency validation:** no broken requirements.
- **Database migration validation:** no new upgrade operations detected.
- **Docker integration:** successful isolated environment verification, including registration, deployment, inference, weighted routing, metrics, restart recovery, and database availability checks.

I independently executed the final pytest, pip check, and Alembic check commands in my local development environment.

## Conclusion

AI was used as an engineering productivity tool throughout this assignment, supporting implementation, testing, technical analysis, and review.

My focus was on maintaining a coherent architectural direction, managing implementation scope, evaluating the generated solutions, and verifying the final deliverable.

The resulting platform satisfies the intended assignment scope while explicitly documenting the limitations and additional engineering work required for a production deployment.