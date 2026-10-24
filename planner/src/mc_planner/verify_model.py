"""``python -B -m mc_planner.verify_model`` - real model call, no game actions.

This is the stage-G verification from spec 12: prove that the configured
OpenAI-compatible endpoint and model actually answer, without sending a single
game action.  It loads the same ``.env`` with ``override=False``, performs one
non-streaming chat completion and prints the model name, base URL, latency,
content length and usage.  The API key is never printed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

from .model_client import ModelClient, ModelError
from .protocol import DEFAULT_BRIDGE_URL

DEFAULT_PROMPT = "请只回复 OK，用于验证模型连通性。"
DEFAULT_MAX_TOKENS = 32


class VerifyConfigError(ValueError):
    pass


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return value.strip() if isinstance(value, str) else default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_planner.verify_model",
        description="verify the configured model without any game action",
    )
    parser.add_argument("--env-file", default=".env", help="dotenv file (override=False)")
    parser.add_argument("--base-url", default=None, help="override LLM_BASE_URL")
    parser.add_argument("--model", default=None, help="override LLM_MODEL")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--thinking", default=None, choices=["enabled", "disabled"])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    env_file = Path(options.env_file)
    if env_file.is_file():
        load_dotenv(env_file, override=False)
    base_url = options.base_url or _env("LLM_BASE_URL")
    model = options.model or _env("LLM_MODEL")
    if not base_url or not model:
        print(
            "verify_model: LLM_BASE_URL and LLM_MODEL must be configured "
            "(this check performs a real model call)",
            file=sys.stderr,
        )
        return 2
    timeout = _env("MC_MODEL_TIMEOUT_S", "10")
    try:
        timeout_s = float(timeout)
    except ValueError:
        print("verify_model: MC_MODEL_TIMEOUT_S must be a number", file=sys.stderr)
        return 2
    if options.timeout is not None:
        timeout_s = float(options.timeout)
    if not timeout_s > 0:
        print("verify_model: timeout must be > 0", file=sys.stderr)
        return 2
    thinking = options.thinking if options.thinking in ("enabled", "disabled") else None
    client = ModelClient(
        base_url=base_url,
        model=model,
        api_key=_env("LLM_API_KEY"),
        timeout_s=timeout_s,
        thinking=thinking,
    )
    started = time.monotonic()
    try:
        result = client.complete(
            [{"role": "user", "content": options.prompt}],
            max_tokens=max(1, int(options.max_tokens)),
            deadline=time.monotonic() + timeout_s,
            max_attempts=1,
        )
    except ModelError as exc:
        print(
            f"verify_model: FAILED category={exc.category} status={exc.status} "
            f"base_url={base_url} model={model} latency_ms={(time.monotonic() - started) * 1000:.0f}",
            file=sys.stderr,
        )
        return 1
    finally:
        client.close()
    print(
        "verify_model: OK "
        f"base_url={base_url} "
        f"model={result.model} "
        f"latency_ms={result.latency_ms:.0f} "
        f"content_chars={len(result.content)} "
        f"usage={result.usage} "
        f"attempts={result.attempts} "
        "(no game action was sent)"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    sys.exit(main())
