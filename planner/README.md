# mc-planner

Python resident coordinator, L3 planner and optional judge for
`mc-companion` (Minecraft Java 1.21.6).  It speaks only two channels:

* the **loopback HTTP bridge** (`schemas/bridge/v1`, `schemaVersion "1"`) to
  claim trusted commands, submit atomic 1..4 step plans, monitor them and post
  stable chat feedback;
* an **OpenAI-compatible** `/chat/completions` endpoint (prefix preserved, e.g.
  `/api/v1/chat/completions`) for L3 planning and short chat.

The Node executor owns the body, priority, cancellation and completion truth.
The model never executes anything here.

## Run

```bash
cd planner
python3.11 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-dev.lock.txt
.venv/bin/pip install --no-deps -e .
cp .env.example .env            # edit locally; never commit it
.venv/bin/python -B -m mc_planner.daemon --base-url http://127.0.0.1:8766 \
  --env-file .env --checkpoint runs/coordinator.json
```

> Pass `--checkpoint runs/coordinator.json` when running inside `planner/`
> (the default relative path `"planner/runs/coordinator.json"` is resolved
> against the current working directory, so running from `planner/` without
> `--checkpoint` creates a nested `planner/planner/runs/` directory).

Useful switches: `--once`, `--duration`, `--judge`, `--stub`, `--plans-file`,
`--no-feedback`, `--checkpoint`, `--poll-ms`, `--planning-timeout`, `--out`.
`--stub` and `--plans-file` are test/offline modes, not model quality.

Verify a real model without any game action:

```bash
.venv/bin/python -B -m mc_planner.verify_model --env-file .env
```

## Test

```bash
.venv/bin/python -B -m pytest tests -q -p no:cacheprovider
```

The cross-language HTTP chain is skipped unless `MC_INTEGRATION_READY` points at
the JSON file written by the Node fixture (`{"baseUrl": "..."}`), as described
in `AGENT_REPRODUCTION_SPEC.md` section 14.2 (or run `node scripts/verify-cross-language.mjs` from repo root).

## Known limitations

See [`../docs/reports/COMPANION_SYSTEM_TECHNICAL_REPORT.md`](../docs/reports/COMPANION_SYSTEM_TECHNICAL_REPORT.md) and module docstrings for the full architecture and safety boundaries.
Summarised: the goal templates are finite (not general NLU); not every bridge
response branch is fully schema-validated; Python checkpoints do not make the
Node in-memory ledger exactly-once across a Node crash; one-shot partial
`collect_blocks` recovery plans are constructed via `arbiter/recovery.py`
(`build_recovery_payload`) inside `arbiter/service.py`, while second-level
recovery or recovery for non-collect skills is disallowed; a hard crash between
a budget reservation and the next checkpoint write can lose that single estimate;
the judge defaults to `shadow` mode and the offline P3 gates are not wired into
auto authorisation (`NOT EVIDENCED`).
