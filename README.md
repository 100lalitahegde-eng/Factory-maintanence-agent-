# Factory Maintenance Agent

The service retrieves synthetic maintenance runbooks for a reported equipment fault, then drafts a shift handoff with citations for a reviewer to check and approve. It uses simulated factory data.

The Python package defines the runtime and development dependencies.  
GitHub Actions workflows are started manually from the Actions tab. They run tests and lint, and the Ollama smoke workflow checks that `llama3.1:8b` responds through both the CLI and Python.

## Agent API

`docker compose up --build` starts the API on `http://127.0.0.1:8000`, trains the predictor during the image build and pulls llama3.2 into a named volume. The first retrieval downloads the embedding model. The interactive API schema is available at `/docs`.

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

## Retrieval evaluation

`docker compose exec -T api python evaluate.py` runs 16 labelled questions across the factory and city collections. Retrieval@3 counts questions whose expected filename appears among the first three vector hits. Citation rate counts questions whose final answer contains the bracketed filename and returns it in the source list. The joint rate requires both on the same question. Each denominator includes all 16 questions, including refusals. The evaluation prints one record per question before the totals.

On 1 December 2026, the Compose evaluation with llama3.2 retrieved the expected source in the top three for **16/16 (100%)**, cited it in the answer for **16/16 (100%)**, and met both conditions for **16/16 (100%)**. These figures measure filename matching on 11 synthetic factory questions and five synthetic city questions. Answer correctness and citation support require separate evaluation. [Evaluation run and per-question output](https://github.com/100lalitahegde-eng/Factory-maintanence-agent-/actions/runs/46631640981)

## Technician console

Run `docker compose up --build` and open <http://localhost:3000>. Enter a machine ID such as `CNC-02` and describe the problem. Open a bracketed citation to inspect the synthetic source, then approve or reject the proposed work order.
