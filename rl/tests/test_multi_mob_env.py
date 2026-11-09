import json
import socket
import threading

from mc_rl.multi_entity import MULTI_OBS_SIZE
from mc_rl.multi_mob_env import MultiMobEnv


class FakeBridge:
    """Minimal TCP bridge that records requests and returns a fixed episode."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.requests = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _entities(self):
        return [
            {"id": 42, "name": "zombie", "distance": 2.0, "dx": 2.0, "dz": 0.0, "dy": 0.0,
             "health": 20.0, "height": 1.95, "bearing": -1.57, "isTarget": True, "visible": 1},
            {"id": 43, "name": "zombie", "distance": 4.0, "dx": 0.0, "dz": 4.0, "dy": 0.0,
             "health": 12.0, "height": 1.95, "bearing": 3.14, "isTarget": True, "visible": 1},
        ]

    def _response(self, req):
        info = {"targets": [{"index": 0, "entityId": 42, "health": 20.0},
                            {"index": 1, "entityId": 43, "health": 12.0}],
                "assist": True, "attackReason": "none"}
        return {"obs": [0.0] * 40, "entities": self._entities(), "selfYaw": 0.25,
                "reward": 0.0, "done": False, "info": info}

    def _run(self):
        conn, _ = self.sock.accept()
        stream = conn.makefile("rwb", buffering=0)
        while True:
            line = stream.readline()
            if not line:
                break
            req = json.loads(line)
            self.requests.append(req)
            if req.get("cmd") == "close":
                break
            stream.write((json.dumps(self._response(req)) + "\n").encode())
        conn.close()


def test_target_slot_maps_to_entity_id_and_obs_shape():
    bridge = FakeBridge()
    env = MultiMobEnv(port=bridge.port)
    try:
        obs, info = env.reset()
        assert obs.shape == (MULTI_OBS_SIZE,)
        assert env.action_masks().tolist() == [1, 1, 1, 0, 0]
        assert info["targets"][0]["entityId"] == 42

        env.step([1, 0, 0, 3, 1, 0, 0, 0, 0, 0])
        step_requests = [r for r in bridge.requests if r.get("cmd") == "step"]
        assert step_requests[-1]["targetId"] == 42

        env.step([0, 0, 0, 3, 1, 0, 0, 0, 0, 0])
        step_requests = [r for r in bridge.requests if r.get("cmd") == "step"]
        assert step_requests[-1]["targetId"] is None
    finally:
        env.close()
