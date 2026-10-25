# mc-judge

Local typed-decision judge for the planner's optional `--judge` path. It speaks
the spec's `v1/systemone` envelope (choice + confidence + probabilities) so
`planner/src/mc_planner/jev_client.py` needs no changes.

Backends:

- `so1` (default): [open-alternative-jev](https://github.com/ikermoel/open-alternative-jev),
  reads option logits once per question; raw probabilities, no generation.
- `rule`: deterministic keyword fallback for tests and no-model environments.

```bash
uv venv judge/.venv --python 3.11
uv pip install --python judge/.venv/bin/python -e "judge[so1]" pytest
node tools/start-judge.mjs --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8791
```

`GET /health`, `POST /v1/systemone`. The server never executes an action and
never returns free text; malformed envelopes get a 400, backend failures a 503.
