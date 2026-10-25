import json
import threading
import urllib.error
import urllib.request

import pytest

from mc_judge.backends import RuleBackend
from mc_judge.server import run_server


@pytest.fixture()
def server():
    httpd = run_server(host="127.0.0.1", port=0, backend=RuleBackend())
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def post(url, payload):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url + "/v1/systemone", data=data, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def envelope(state="主人说：跟着我"):
    return {
        "state": state,
        "model": "rule-test",
        "questions": {
            "answer": {
                "type": "choice",
                "criteria": {"follow": "跟随3秒", "inventory": "查看背包", "other": "不适用"},
            }
        },
    }


def test_health(server):
    with urllib.request.urlopen(server + "/health", timeout=5) as response:
        body = json.loads(response.read())
    assert response.status == 200
    assert body["ok"] is True
    assert body["protocol"] == "v1/systemone"


def test_choice_roundtrip(server):
    status, body = post(server, envelope())
    assert status == 200
    answer = body["answers"]["answer"]
    assert answer["choice"] == "follow"
    assert set(answer["probabilities"]) == {"follow", "inventory", "other"}
    assert abs(sum(answer["probabilities"].values()) - 1.0) < 1e-9
    assert body["usage"]["latency_ms"] >= 0


def test_malformed_request_is_400(server):
    status, body = post(server, {"questions": {}})
    assert status == 400
    assert body["error"]["type"] == "invalid_request"


def test_unknown_route_is_404(server):
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(server + "/nope", timeout=5)
    assert info.value.code == 404
