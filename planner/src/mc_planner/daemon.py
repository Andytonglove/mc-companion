"""``python -B -m mc_planner.daemon`` - resident coordinator entry point.

CLI (spec 8.1)::

    --base-url / --env-file / --checkpoint / --planning-timeout / --poll-ms
    --once / --duration / --judge / --plans-file / --stub / --no-feedback / --out

``.env`` is loaded with ``override=False``: the current process environment wins.
Relative paths resolve against the launch CWD.  The default checkpoint is
``planner/runs/coordinator.json``.

The daemon refuses to start as a second writer (checkpoint lock), never resets
a corrupt checkpoint, and exits non-zero with diagnostics when ``--once`` is
requested and the bridge is unreachable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv

from .arbiter.budget import BudgetLedger, InferenceLimiter, PriceTable
from .arbiter.checkpoint import (
    CheckpointCorrupt,
    CheckpointError,
    CheckpointLocked,
    CheckpointStore,
)
from .arbiter.judge import JudgeService
from .arbiter.replay import OfflinePlanner, ReplayPlanner, StubPlanner
from .arbiter.runner import PlanningRunner
from .arbiter.service import Coordinator, CoordinatorConfig, CoordinatorError
from .bridge.client import BridgeClient, BridgeError, BridgeUnavailable
from .dialogue import Dialogue
from .jev_client import DEFAULT_JEV_ENDPOINT, DEFAULT_JEV_MODEL, TypedJudgeClient
from .model_client import ModelClient
from .planner import LlmPlanner
from .system1_gate import (
    DEFAULT_SYSTEM1_MIN_CONFIDENCE,
    DEFAULT_SYSTEM1_SILENT_MIN_CONFIDENCE,
    DEFAULT_SYSTEM1_TIMEOUT_S,
    System1Gate,
    System1Mode,
)
from .protocol import (
    DEFAULT_BRIDGE_URL,
    DEFAULT_PLANNING_TIMEOUT_S,
    MAX_PLANNING_TIMEOUT_S,
    MAX_POLL_MS,
    MIN_POLL_MS,
)

DEFAULT_CHECKPOINT = "planner/runs/coordinator.json"
DEFAULT_ONCE_TIMEOUT_S = 120.0
MODES = ("online", "offline", "stub", "replay")


class ConfigError(ValueError):
    """One or more configuration values are invalid; collected, not guessed."""


def _env(env: Mapping[str, str], name: str, default: str = "") -> str:
    value = env.get(name)
    return value.strip() if isinstance(value, str) else default


def _parse_bool(value: str, *, name: str) -> bool:
    text = (value or "").strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise ConfigError(f"{name} must be a boolean (1/0, true/false, yes/no, on/off)")


def _parse_float(value: str, *, name: str, default: float) -> float:
    text = (value or "").strip()
    if not text:
        return default
    try:
        parsed = float(text)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        raise ConfigError(f"{name} must be finite")
    return parsed


def _parse_int(value: str, *, name: str, default: int) -> int:
    text = (value or "").strip()
    if not text:
        return default
    try:
        return int(text, 10)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer") from exc


def _thinking(value: str) -> str | None:
    text = (value or "").strip().lower()
    if text in ("", "none", "default"):
        return None
    if text in ("enabled", "disabled"):
        return text
    raise ConfigError("LLM_THINKING must be enabled, disabled or empty")


def _load_env_file(path: str | None) -> None:
    if not path:
        return
    candidate = Path(path)
    if candidate.is_file():
        load_dotenv(candidate, override=False)


@dataclass
class Runtime:
    """Everything the coordinator needs, built from args + environment."""

    options: argparse.Namespace
    env: dict[str, str]
    coordinator_config: CoordinatorConfig
    bridge: BridgeClient
    checkpoint: CheckpointStore
    budget: BudgetLedger
    limiter: InferenceLimiter
    planner: Any
    runner: PlanningRunner
    judge: JudgeService | None
    dialogue: Dialogue
    model_client: ModelClient | None
    system1_gate: System1Gate | None = None
    warnings: list[str] = field(default_factory=list)


def _price(value: str, *, name: str) -> float:
    parsed = _parse_float(value, name=name, default=0.0)
    if parsed < 0:
        raise ConfigError(f"{name} must be non-negative")
    return parsed


def build_runtime(
    options: argparse.Namespace,
    env: Mapping[str, str] | None = None,
    *,
    transport: Any = None,
    log=None,
) -> Runtime:
    """Build and validate the whole runtime; raises :class:`ConfigError`."""
    env = dict(os.environ if env is None else env)
    logger = log or (lambda message: None)
    warnings: list[str] = []

    base_url = options.base_url or _env(env, "MC_BRIDGE_URL") or DEFAULT_BRIDGE_URL
    planning_timeout = float(options.planning_timeout)
    if not 0 < planning_timeout <= MAX_PLANNING_TIMEOUT_S:
        raise ConfigError(
            f"planning-timeout must be in (0, {MAX_PLANNING_TIMEOUT_S}] seconds"
        )
    poll_ms = int(options.poll_ms)
    if not MIN_POLL_MS <= poll_ms <= MAX_POLL_MS:
        clamp = max(MIN_POLL_MS, min(MAX_POLL_MS, poll_ms))
        warnings.append(f"poll-ms {poll_ms} clamped to {clamp}")
        poll_ms = clamp

    mode = _env(env, "MC_MODEL_MODE", "online").lower() or "online"
    if mode not in MODES:
        raise ConfigError(f"MC_MODEL_MODE must be one of {list(MODES)}")
    if options.plans_file:
        mode = "replay"
    if options.stub:
        mode = "stub"

    model_timeout_s = _parse_float(
        _env(env, "MC_MODEL_TIMEOUT_S", str(DEFAULT_PLANNING_TIMEOUT_S)),
        name="MC_MODEL_TIMEOUT_S",
        default=DEFAULT_PLANNING_TIMEOUT_S,
    )
    if model_timeout_s <= 0:
        raise ConfigError("MC_MODEL_TIMEOUT_S must be > 0")
    rpm = _parse_int(_env(env, "MC_INFERENCE_RPM", "60"), name="MC_INFERENCE_RPM", default=60)
    if rpm <= 0:
        raise ConfigError("MC_INFERENCE_RPM must be > 0")
    concurrency = _parse_int(
        _env(env, "MC_INFERENCE_MAX_CONCURRENCY", "1"),
        name="MC_INFERENCE_MAX_CONCURRENCY",
        default=1,
    )
    if concurrency <= 0:
        raise ConfigError("MC_INFERENCE_MAX_CONCURRENCY must be > 0")
    budget_limit = _parse_float(_env(env, "MC_BUDGET_USD", "1"), name="MC_BUDGET_USD", default=1.0)
    if budget_limit < 0:
        raise ConfigError("MC_BUDGET_USD must be non-negative")

    llm_base = _env(env, "LLM_BASE_URL")
    llm_model = _env(env, "LLM_MODEL")
    llm_key = _env(env, "LLM_API_KEY")
    thinking = _thinking(_env(env, "LLM_THINKING"))
    llm_in = _price(_env(env, "LLM_INPUT_USD_PER_M", "0.5"), name="LLM_INPUT_USD_PER_M")
    llm_out = _price(_env(env, "LLM_OUTPUT_USD_PER_M", "1.5"), name="LLM_OUTPUT_USD_PER_M")
    judge_model = _env(env, "MC_JUDGE_MODEL") or _env(env, "JEV_MODEL")
    judge_in = _price(_env(env, "MC_JUDGE_INPUT_USD_PER_M", "0.5"), name="MC_JUDGE_INPUT_USD_PER_M")
    judge_out = _price(
        _env(env, "MC_JUDGE_OUTPUT_USD_PER_M", "1.5"), name="MC_JUDGE_OUTPUT_USD_PER_M"
    )

    entries: dict[str, tuple[float, float]] = {}
    if llm_model:
        entries[llm_model.lower()] = (llm_in, llm_out)
    if judge_model and judge_model.lower() != (llm_model or "").lower():
        entries[judge_model.lower()] = (judge_in, judge_out)
    prices = PriceTable(entries=entries, default=(llm_in, llm_out))
    budget = BudgetLedger(limit_usd=budget_limit, prices=prices)
    limiter = InferenceLimiter(rpm=rpm, concurrency=concurrency)

    checkpoint_path = (
        options.checkpoint
        or _env(env, "MC_CHECKPOINT")
        or DEFAULT_CHECKPOINT
    )
    checkpoint = CheckpointStore(Path(checkpoint_path))

    bridge = BridgeClient(base_url, timeout_s=max(2.0, model_timeout_s))

    model_client: ModelClient | None = None
    planner: Any
    if mode == "stub":
        planner = StubPlanner()
        logger("planner mode: STUB (test-only, not a language model)")
    elif mode == "replay":
        if not options.plans_file:
            raise ConfigError("--plans-file is required for replay mode")
        try:
            planner = ReplayPlanner.from_file(options.plans_file)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot load plans file: {exc}") from exc
        logger("planner mode: REPLAY (plans served from a file, not a language model)")
    elif mode == "offline":
        planner = OfflinePlanner()
        logger("planner mode: OFFLINE (no model planning)")
    else:
        if not llm_base or not llm_model:
            warnings.append(
                "LLM_BASE_URL or LLM_MODEL is empty: L3 is disabled, "
                "only local read-only replies and rules are available"
            )
            planner = OfflinePlanner()
            mode = "offline"
        else:
            model_client = ModelClient(
                base_url=llm_base,
                model=llm_model,
                api_key=llm_key,
                timeout_s=model_timeout_s,
                thinking=thinking,
                budget=budget,
                limiter=limiter,
                transport=transport,
            )
            planner = LlmPlanner(model_client, log=logger)

    judge = JudgeService.create(
        enabled=bool(options.judge),
        env=env,
        stub_or_replay=mode in ("stub", "replay", "offline"),
        transport=transport,
        budget=budget,
        limiter=limiter,
        log=logger,
    )
    high_risk = tuple(
        item.strip()
        for item in _env(env, "MC_HIGH_RISK_SKILLS", "collect_blocks").split(",")
        if item.strip()
    ) or ("collect_blocks",)

    dialogue = Dialogue(model_client, log=logger)
    runner = PlanningRunner(planner=planner, judge=judge, log=logger)

    quick_actions = bool(options.quick_actions) or _env(env, "MC_QUICK_ACTIONS", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    quick_judge = _env(env, "MC_QUICK_JUDGE", "").strip().lower() in ("1", "true", "yes", "on")
    try:
        quick_min_score = float(_env(env, "MC_QUICK_MIN_SCORE", "0.6"))
    except ValueError:
        quick_min_score = 0.6
    if quick_actions and judge is None:
        warnings.append("--quick-actions needs --judge; the quick lane stays disabled")
        quick_actions = False

    proactive_env = _env(env, "MC_PROACTIVE", "").strip().lower()
    if getattr(options, "no_proactive", False) or proactive_env in ("0", "false", "no", "off"):
        proactive_enabled = False
    elif getattr(options, "proactive", False) or proactive_env in ("1", "true", "yes", "on"):
        proactive_enabled = True
    else:
        # Enable proactively by default in real online mode (off in stub/offline/replay tests)
        proactive_enabled = mode == "online" and not bool(options.once)
    autonomy = _env(env, "MC_AUTONOMY", "lively").strip().lower() or "lively"
    if autonomy not in ("obedient", "partner", "lively"):
        autonomy = "lively"
    world_db_path = (
        str(Path(checkpoint.path).with_name("world.db"))
        if proactive_enabled
        else None
    )

    system1_gate: System1Gate | None = None
    jev_base = _env(env, "JEV_BASE_URL").strip()
    sys1_mode_raw = _env(env, "MC_SYSTEM1_MODE", "").strip().lower()
    if proactive_enabled and jev_base and mode == "online":
        sys1_mode: System1Mode = (
            sys1_mode_raw  # type: ignore[assignment]
            if sys1_mode_raw in ("off", "shadow", "active")
            else "active"
        )
        if sys1_mode != "off":
            jev_model = _env(env, "JEV_MODEL", DEFAULT_JEV_MODEL).strip() or DEFAULT_JEV_MODEL
            jev_endpoint = _env(env, "JEV_ENDPOINT", DEFAULT_JEV_ENDPOINT).strip() or DEFAULT_JEV_ENDPOINT
            jev_key = _env(env, "JEV_API_KEY").strip() or None
            sys1_min_conf = _parse_float(
                _env(env, "MC_SYSTEM1_MIN_CONFIDENCE", str(DEFAULT_SYSTEM1_MIN_CONFIDENCE)),
                name="MC_SYSTEM1_MIN_CONFIDENCE",
                default=DEFAULT_SYSTEM1_MIN_CONFIDENCE,
            )
            sys1_silent_conf = _parse_float(
                _env(env, "MC_SYSTEM1_SILENT_CONFIDENCE", str(DEFAULT_SYSTEM1_SILENT_MIN_CONFIDENCE)),
                name="MC_SYSTEM1_SILENT_CONFIDENCE",
                default=DEFAULT_SYSTEM1_SILENT_MIN_CONFIDENCE,
            )
            sys1_client = TypedJudgeClient(
                base_url=jev_base,
                endpoint=jev_endpoint,
                api_key=jev_key,
                model=jev_model,
                timeout_s=DEFAULT_SYSTEM1_TIMEOUT_S,
                transport=transport,
            )
            system1_gate = System1Gate(
                client=sys1_client,
                mode=sys1_mode,
                min_confidence=sys1_min_conf,
                silent_min_confidence=sys1_silent_conf,
                log=logger,
            )
            logger(
                f"system1 jev gate enabled: mode={sys1_mode} url={sys1_client.endpoint_url()} "
                f"model={jev_model} min_conf={sys1_min_conf:.2f}"
            )

    coordinator_config = CoordinatorConfig(
        planning_timeout=planning_timeout,
        poll_ms=poll_ms,
        judge_enabled=judge is not None,
        feedback_enabled=not bool(options.no_feedback),
        once_timeout_s=float(options.once_timeout),
        mode=mode,
        model_timeout_s=model_timeout_s,
        plan_poll_ms=max(MIN_POLL_MS, min(MAX_POLL_MS, poll_ms)),
        max_model_admissions=2,
        high_risk_skills=high_risk,
        label=mode,
        quick_actions=quick_actions,
        quick_judge=quick_judge,
        quick_min_score=quick_min_score,
        proactive_enabled=proactive_enabled,
        autonomy=autonomy,
        world_db_path=world_db_path,
    )
    return Runtime(
        options=options,
        env=env,
        coordinator_config=coordinator_config,
        bridge=bridge,
        checkpoint=checkpoint,
        budget=budget,
        limiter=limiter,
        planner=planner,
        runner=runner,
        judge=judge,
        dialogue=dialogue,
        model_client=model_client,
        system1_gate=system1_gate,
        warnings=warnings,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_planner.daemon",
        description="mc-companion resident planner coordinator",
    )
    parser.add_argument("--base-url", default=None, help="loopback bridge base URL")
    parser.add_argument("--env-file", default=".env", help="dotenv file (override=False)")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=f"checkpoint path (default {DEFAULT_CHECKPOINT}, relative to CWD)",
    )
    parser.add_argument(
        "--planning-timeout",
        type=float,
        default=DEFAULT_PLANNING_TIMEOUT_S,
        help="seconds from command.at to the acceptance deadline (0 < v <= 10)",
    )
    parser.add_argument(
        "--poll-ms",
        type=int,
        default=200,
        help=f"poll interval in ms (default 200, clamped to {MIN_POLL_MS}..{MAX_POLL_MS})",
    )
    parser.add_argument("--once", action="store_true", help="single pass, then exit")
    parser.add_argument("--duration", type=float, default=None, help="run for N seconds")
    parser.add_argument("--judge", action="store_true", help="enable the optional judge")
    parser.add_argument(
        "--quick-actions",
        action="store_true",
        help="enable the deterministic quick-action lane (requires --judge)",
    )
    parser.add_argument("--plans-file", default=None, help="replay plans JSON")
    parser.add_argument("--stub", action="store_true", help="use the deterministic stub planner")
    parser.add_argument("--no-feedback", action="store_true", help="do not POST /say")
    parser.add_argument("--proactive", action="store_true", help="enable proactive companion brain")
    parser.add_argument("--no-proactive", action="store_true", help="disable proactive companion brain")
    parser.add_argument("--out", default=None, help="write a JSON run report here")
    parser.add_argument(
        "--once-timeout",
        type=float,
        default=DEFAULT_ONCE_TIMEOUT_S,
        help=f"upper bound for --once (default {DEFAULT_ONCE_TIMEOUT_S:g}s)",
    )
    return parser


async def _run(runtime: Runtime, options: argparse.Namespace) -> dict[str, Any]:
    coordinator = Coordinator(
        config=runtime.coordinator_config,
        bridge=runtime.bridge,
        checkpoint=runtime.checkpoint,
        runner=runtime.runner,
        budget=runtime.budget,
        judge=runtime.judge,
        dialogue=runtime.dialogue,
        system1_gate=runtime.system1_gate,
        log=_print_diagnostics,
    )
    try:
        return await coordinator.run(once=bool(options.once), duration=options.duration)
    finally:
        if runtime.system1_gate is not None:
            runtime.system1_gate.client.close()


def _print_diagnostics(message: str) -> None:
    print(f"mc_planner.daemon: {message}", file=sys.stderr)


def _write_report(path: str | None, report: Mapping[str, Any]) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, target)


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: Any = None,
    env: Mapping[str, str] | None = None,
) -> int:
    # Ensure UTF-8 console output on Windows (avoids GBK/CP936 UnicodeEncodeError).
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = build_parser()
    options = parser.parse_args(argv)
    try:
        _load_env_file(options.env_file)
    except OSError as exc:
        _print_diagnostics(f"cannot read env file: {exc}")
        return 2
    effective_env = dict(os.environ if env is None else env)
    try:
        runtime = build_runtime(options, effective_env, transport=transport, log=_print_diagnostics)
    except ConfigError as exc:
        _print_diagnostics(f"configuration error: {exc}")
        return 2
    for warning in runtime.warnings:
        _print_diagnostics(f"warning: {warning}")
    try:
        report = asyncio.run(_run(runtime, options))
    except CheckpointLocked as exc:
        _print_diagnostics(f"refusing to start a second writer: {exc}")
        return 2
    except CheckpointCorrupt as exc:
        _print_diagnostics(f"checkpoint is corrupt and will not be reset: {exc}")
        return 2
    except CheckpointError as exc:
        _print_diagnostics(f"checkpoint error: {exc}")
        return 2
    except CoordinatorError as exc:
        _print_diagnostics(f"coordinator failed: {exc}")
        return 2
    except BridgeUnavailable as exc:
        _print_diagnostics(f"bridge unreachable: {exc}")
        return 2
    except KeyboardInterrupt:  # pragma: no cover - interactive
        _print_diagnostics("interrupted; local inference cancelled, accepted plans continue on Node")
        return 130
    try:
        _write_report(options.out, report)
    except OSError as exc:
        _print_diagnostics(f"cannot write report: {exc}")
        return 2
    summary = (
        f"session={report.get('sessionId')} cursor={report.get('cursor')} "
        f"commands={len(report.get('commands') or [])} "
        f"outbox_pending={sum(1 for e in report.get('outbox') or [] if e.get('status') == 'pending')} "
        f"budget_spent={report.get('budget', {}).get('rollingSpentUsd')}"
    )
    print(f"mc_planner.daemon: done ({summary})")
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    sys.exit(main())
