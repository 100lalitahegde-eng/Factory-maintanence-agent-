# Factory Maintenance Agent

A technician enters a machine ID and a reported fault. The service scores failure risk with a trained model, retrieves cited excerpts from synthetic maintenance notes, drafts a repair plan, and pauses for a reviewer to approve or reject a simulated work order.

![Technician console: enter a machine ID, review a cited plan, and approve a work order](docs/technician-console.gif)

The clip is the React console driven by a local mock of the API, so the flow can be shown without starting Ollama. The 42.0% failure risk in the clip is mock review data, not a model score.

## Architecture

```mermaid
flowchart LR
  console[Technician console] --> api[FastAPI]
  api --> agent[LangGraph agent]
  agent --> sensors[SQLite sensor readings]
  agent --> model[Failure prediction model]
  agent --> rag[RAG over synthetic manuals]
  agent --> llm[Ollama]
  agent --> approval[Human approval]
  approval --> orders[SQLite work orders]
```

The technician console is a TypeScript and React app. FastAPI exposes `POST /diagnose` and `POST /approve`. The agent parses the machine ID, reads the simulated sensors, runs the model, retrieves manual excerpts, drafts a cited plan, retries when the self-check fails, and writes a work order only after a human approval.

## How to run

```sh
docker compose up --build
```

Open <http://localhost:3000> for the console. The API listens on `http://127.0.0.1:8000` (schema at `/docs`). The first start trains the predictor during the image build, pulls llama3.2, and downloads the embedding model on the first retrieval.

```sh
curl -s http://localhost:8000/diagnose -H 'Content-Type: application/json' \
  -d '{"request":"Check CNC-03 for high torque and chatter"}'
```

A pending incident includes an incident ID and the plan to review. Submit the ID with a JSON boolean after reviewing the plan. A rejected or completed incident cannot be approved again.

```sh
curl -s http://localhost:8000/approve -H 'Content-Type: application/json' \
  -d '{"incident_id":"<incident ID from diagnosis>","approved":false}'
```

The API uses a single worker and in-memory incident checkpoints. Restarting the process clears pending reviews. Work orders use container-local SQLite. The loopback API is intended for a trusted reviewer.

The Python package defines the runtime and development dependencies. GitHub Actions workflows are started manually from the Actions tab. They run tests and lint, and the Ollama smoke workflow checks that `llama3.1:8b` responds through both the CLI and Python.

## Evaluation

### Failure prediction

These scores come from `python -m factory_maintenance.train` and match the checked-in file `artifacts/failure-metrics.json`. They were reproduced locally on 1 December 2026. The held-out test set has 2,000 rows (68 failures) from the AI4I 2020 dataset, with seed 42 and a decision threshold of 0.5. The random forest is the model used at runtime. Figures are rounded to three decimal places.

| Model | Precision | Recall | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Random forest | 0.889 | 0.588 | 0.708 | 0.984 |
| Logistic regression | 0.141 | 0.838 | 0.242 | 0.821 |
| Always-healthy baseline | 0.000 | 0.000 | 0.000 | 0.966 |

The always-healthy baseline has high accuracy because failures are rare, which is why F1 is the more useful figure here. Raw values, including true-positive and false-positive counts, are in `artifacts/failure-metrics.json`.

### Retrieval and citation

`docker compose exec -T api python evaluate.py` runs 16 labelled questions across the factory and city collections. Retrieval@3 counts questions whose expected filename appears among the first three vector hits. Citation rate counts questions whose final answer contains the bracketed filename and returns it in the source list. The joint rate requires both on the same question. Each denominator includes all 16 questions, including refusals.

On 1 December 2026, the Compose evaluation with llama3.2 retrieved the expected source in the top three for **16/16 (100%)**, cited it in the answer for **16/16 (100%)**, and met both conditions for **16/16 (100%)**. These figures measure filename matching on 11 synthetic factory questions and five synthetic city questions. They were not re-run locally for this README. Answer correctness and citation support require separate evaluation. [Evaluation run and per-question output](https://github.com/100lalitahegde-eng/Factory-maintanence-agent-/actions/runs/46631640981)

## Limits

- The maintenance notes and city documents are synthetic. They are not real factory manuals or official guidance.
- The live sensor table is a small simulated set (CNC-01, CNC-02 and CNC-03). The failure model is trained on the public [AI4I 2020 Predictive Maintenance](https://doi.org/10.24432/C5HS5C) dataset, which is itself synthetic.
- Answers come from a local Ollama model (llama3.2 in Compose). Incident checkpoints are held in memory, so a restart drops pending reviews.

## What is next

- Persist incident checkpoints so a restart does not drop a pending review.
- Measure whether cited answers are actually correct, not only whether the expected filename is retrieved and cited.
- After you are happy with this write-up, decide whether to make the repository public and how to describe it on a CV or LinkedIn.
