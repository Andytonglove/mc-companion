"""Local ``v1/systemone`` HTTP server (spec 9.1 envelope).

Run:
    judge/.venv/bin/python -m mc_judge.server --backend so1 \
        --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8790

The server only answers typed choice questions; it never executes actions and
never returns free text.  Malformed requests get a JSON error, backend failures
get a 5xx, and every response satisfies the client's distribution checks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping

from .backends import make_backend
from .envelope import EnvelopeError, build_answer, parse_request

MAX_BODY_BYTES = 256 * 1024


def _json_response(handler: BaseHTTPRequestHandler, status: int, payload: Mapping[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("content-type", "application/json; charset=utf-8")
    handler.send_header("content-length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def make_handler(backend: Any) -> type[BaseHTTPRequestHandler]:
    started = time.time()

    class Handler(BaseHTTPRequestHandler):
        server_version = "mc-judge/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
            sys.stderr.write(
                f"{time.strftime('%Y-%m-%dT%H:%M:%S')} judge {self.address_string()} {fmt % args}\n"
            )

        def _read_json(self) -> Any:
            length = int(self.headers.get("content-length") or 0)
            if length <= 0:
                raise EnvelopeError("empty request body")
            if length > MAX_BODY_BYTES:
                raise EnvelopeError(f"request body exceeds {MAX_BODY_BYTES} bytes")
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise EnvelopeError(f"invalid JSON body: {exc}") from exc

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                _json_response(
                    self,
                    200,
                    {
                        "ok": True,
                        "backend": getattr(backend, "name", "unknown"),
                        "uptime_s": round(time.time() - started, 1),
                        "protocol": "v1/systemone",
                    },
                )
                return
            _json_response(self, 404, {"error": {"type": "not_found", "message": self.path}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/systemone":
                _json_response(self, 404, {"error": {"type": "not_found", "message": self.path}})
                return
            request_started = time.monotonic()
            try:
                payload = self._read_json()
                question = parse_request(payload)
                scores = backend.decide(question.state, question.instructions, question.criteria)
                usage = backend.usage(question.state, question.instructions)
                answer = build_answer(question, scores, usage=usage)
            except EnvelopeError as exc:
                _json_response(self, 400, {"error": {"type": "invalid_request", "message": str(exc)}})
                return
            except Exception as exc:  # backend failures are reported, never hidden
                _json_response(
                    self,
                    503,
                    {"error": {"type": "backend_error", "message": str(exc)[:400]}},
                )
                return
            latency_ms = round((time.monotonic() - request_started) * 1000, 1)
            answer.setdefault("usage", {})["latency_ms"] = latency_ms
            _json_response(self, 200, answer)

    return Handler


def run_server(
    *,
    host: str,
    port: int,
    backend: Any,
    ready_callback: Any = None,
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(backend))
    if ready_callback is not None:
        ready_callback(server)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local v1/systemone typed-decision judge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--backend", choices=("so1", "rule"), default="so1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default=None, help="hf device, e.g. mps or cpu")
    parser.add_argument("--mode", default="separate", choices=("separate", "packed"))
    parser.add_argument("--warmup", action="store_true", help="load the model before serving")
    args = parser.parse_args(argv)

    backend = make_backend(args.backend, model=args.model, device=args.device, mode=args.mode)
    if args.warmup and hasattr(backend, "_load"):
        backend._load()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    sys.stderr.write(
        f"mc-judge listening on http://{args.host}:{args.port} backend={getattr(backend, 'name', args.backend)}\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
