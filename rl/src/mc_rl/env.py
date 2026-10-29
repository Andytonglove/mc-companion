"""Gymnasium client for the isolated Minecraft RL bridge (``mc-rl-v2``).

Contract highlights (`mc-rl-v2`, spec 10.x plus the task extension):

* loopback HTTP only, no userinfo/query/fragment, root path;
* every request carries ``X-Training-Token``; every POST additionally carries
  a per-instance ``X-Training-Client`` (uuid4 hex, 8..128 safe characters);
* 48-float32 observations and ``MultiDiscrete([3,3,5,3,2,2,2,2])`` actions;
* two tasks (``duel``, ``navigate``) selectable per environment and reset;
* ``reset`` returns ``(obs, info)`` and ``step`` returns the Gymnasium
  5-tuple; episode/step identifiers are checked exactly;
* a timeout or HTTP failure during ``step`` means the effect is *unknown*:
  the client never blind-retries, makes a best-effort ``POST /stop``, records
  ``last_stop_error`` and permanently faults that instance.  Callers create a
  new :class:`MinecraftEnv`.

The client never prints or stores the token in artifacts.  ``close()`` only
releases the bridge HTTP owner; it does not stop the Java server or Node.
"""

from __future__ import annotations

import ipaddress
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import gymnasium as gym
import httpx
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding

__all__ = [
    "ACTION_NVEC",
    "ACTION_NVEC_COMBAT",
    "DEFAULT_TOKEN_FILE",
    "DEFAULT_TIMEOUT_S",
    "FEATURE_NAMES",
    "MinecraftEnv",
    "OBSERVATION_SIZE",
    "PROTOCOL_VERSION",
    "EnvAuthError",
    "EnvClosedError",
    "EnvConfigError",
    "EnvConflictError",
    "EnvFaultedError",
    "EnvNotReadyError",
    "EnvProtocolError",
    "EnvTransportError",
    "MinecraftEnvError",
    "default_token_file",
    "load_token",
    "resolve_token",
    "validate_base_url",
]

PROTOCOL_VERSION = "mc-rl-v2"
OBSERVATION_SIZE = 48
ACTION_NVEC: tuple[int, ...] = (3, 3, 5, 3, 2, 2, 2, 2)
ACTION_NVEC_COMBAT: tuple[int, ...] = (3, 3, 7, 3, 2, 2, 2, 2, 3)
ACTION_HEADS: tuple[str, ...] = (
    "forward",
    "strafe",
    "yaw",
    "pitch",
    "attack",
    "shield",
    "jump",
    "sprint",
)
TASKS: tuple[str, ...] = ("duel", "navigate", "combat")
DEFAULT_TASK = "duel"
DEFAULT_TIMEOUT_S = 15.0
MAX_SEED = (1 << 53) - 1

# Exact order from spec 10.3; must not be reordered or extended.
FEATURE_NAMES: tuple[str, ...] = (
    "selfHealth",
    "targetHealth",
    "distance",
    "yawError",
    "pitchError",
    "sinYawError",
    "cosYawError",
    "attackCooldown",
    "visible",
    "onGround",
    "velocityForward",
    "velocityRight",
    "velocityY",
    "targetVelocityForward",
    "targetVelocityRight",
    "targetPresent",
    "lastSelfDamage",
    "lastTargetDamage",
    "timeRemaining",
    "edgeForward",
    "edgeBack",
    "edgeLeft",
    "edgeRight",
    "frontBlocked",
    "targetDx",
    "targetDz",
    "targetDy",
    "shieldActive",
    "attackIssued",
    "stagePursuit",
    "inAttackRange",
    "hasWeapon",
    "goalForward",
    "goalRight",
    "goalDy",
    "goalDistance",
    "goalSinYawError",
    "goalCosYawError",
    "gapAhead",
    "headBlocked",
    "wallAhead",
    "solidLeft",
    "solidRight",
    "goalVelocityAlign",
    "taskNavigate",
    "jumpReady",
    "sprintActive",
    "courseProgress",
)

COMBAT_OBSERVATION_SIZE = 92
COMBAT_OPPONENTS: tuple[str, ...] = ("zombie", "skeleton", "creeper", "spider", "cow")
COMBAT_WEAPONS: tuple[str, ...] = ("iron_sword", "iron_axe", "fist")
COMBAT_ARMORS: tuple[str, ...] = ("iron_chestplate", "none")
DEFAULT_COMBAT_LOADOUT = {"weapon": "iron_sword", "shield": True, "armor": "iron_chestplate"}


def _validate_combat_loadout(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EnvConfigError("combat loadout must be a mapping")
    unknown = set(value) - {"weapon", "shield", "armor"}
    if unknown:
        raise EnvConfigError(f"unsupported loadout keys: {', '.join(sorted(unknown))}")
    weapon = value.get("weapon", DEFAULT_COMBAT_LOADOUT["weapon"])
    shield = value.get("shield", DEFAULT_COMBAT_LOADOUT["shield"])
    armor = value.get("armor", DEFAULT_COMBAT_LOADOUT["armor"])
    if weapon not in COMBAT_WEAPONS:
        raise EnvConfigError(f"loadout.weapon must be one of {COMBAT_WEAPONS}")
    if not isinstance(shield, bool):
        raise EnvConfigError("loadout.shield must be a boolean")
    if armor not in COMBAT_ARMORS:
        raise EnvConfigError(f"loadout.armor must be one of {COMBAT_ARMORS}")
    return {"weapon": weapon, "shield": shield, "armor": armor}
COMBAT_FEATURE_NAMES: tuple[str, ...] = (
    "selfHealth",
    "selfAbsorption",
    "selfFood",
    "armorPoints",
    "weaponDamage",
    "weaponSpeed",
    "shieldActive",
    "attackCooldown",
    "onGround",
    "velocityForward",
    "velocityRight",
    "velocityY",
    "selfX",
    "selfZ",
    "boundaryDistance",
    "targetPresent",
    "targetZombie",
    "targetSkeleton",
    "targetCreeper",
    "targetOther",
    "distance",
    "targetDx",
    "targetDz",
    "targetDy",
    "yawError",
    "pitchError",
    "visible",
    "targetVelocityForward",
    "targetVelocityRight",
    "estimatedTargetHealth",
    "targetHealthUncertainty",
    "estimatedTargetReady",
    "targetReadyUncertainty",
    "inAttackRange",
    "targetArmorPoints",
    "targetWeaponClass",
    "ageSinceTargetSwing",
    "ageSinceTargetHit",
    "targetAttacksLast2s",
    "recentSelfDamage",
    "recentTargetDamage",
    "projectileAge",
    "projectileThreat",
    "fuseEstimate",
    "timeRemaining",
    "edgeForward",
    "edgeBack",
    "edgeLeft",
    "edgeRight",
    "frontBlocked",
    "jumpReady",
    "sprintActive",
    "selfYaw",
    "selfPitch",
    "event0Age",
    "event0Actor",
    "event0Type",
    "event0Magnitude",
    "event0DirForward",
    "event0DirRight",
    "event1Age",
    "event1Actor",
    "event1Type",
    "event1Magnitude",
    "event1DirForward",
    "event1DirRight",
    "event2Age",
    "event2Actor",
    "event2Type",
    "event2Magnitude",
    "event2DirForward",
    "event2DirRight",
    "event3Age",
    "event3Actor",
    "event3Type",
    "event3Magnitude",
    "event3DirForward",
    "event3DirRight",
    "selfFireTicks",
    "targetHeight",
    "usingItem",
    "bowDrawTicks",
    "arrowCount",
    "selectedItemClass",
    "offhandShield",
    "projectileInFlight",
    "lastProjectileAge",
    "aimArc",
    "projectileRelativeForward",
    "projectileRelativeRight",
    "projectileDistance",
    "projectileTimeToImpact",
)

_TOKEN_ENV = "MC_RL_TOKEN"
_TOKEN_FILE_ENV = "MC_RL_TOKEN_FILE"
_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_ALLOWED_STAGES = ("stationary", "pursuit")
_MAX_BODY_BYTES = 8192
_OBS_TOLERANCE = 1e-6


class MinecraftEnvError(RuntimeError):
    """Base class for all client errors."""


class EnvConfigError(MinecraftEnvError, ValueError):
    """Invalid constructor/configuration input (URL, token, stage, seed...)."""


class EnvProtocolError(MinecraftEnvError):
    """The bridge returned something that violates the ``mc-rl-v2`` contract."""


class EnvNotReadyError(EnvProtocolError):
    """The bridge answered but reported ``ready=false``."""


class EnvConflictError(EnvProtocolError):
    """The bridge refused a step/reset with HTTP 409.

    The server explicitly rejected the request and (per spec 10.6) does not
    stop the current legal episode.  The client surfaces the conflict instead
    of retrying; the environment is not faulted because no action was applied.
    """


class EnvTransportError(MinecraftEnvError):
    """Network/timeout/HTTP-level failure while talking to the bridge."""


class EnvAuthError(EnvTransportError):
    """The bridge rejected the token (HTTP 401/403)."""


class EnvFaultedError(MinecraftEnvError):
    """This environment instance cannot be used any more; create a new one."""


class EnvClosedError(EnvFaultedError):
    """The environment was closed."""


def _repo_root() -> Path:
    # rl/src/mc_rl/env.py -> rl/src/mc_rl -> rl/src -> rl -> repository root
    return Path(__file__).resolve().parents[3]


def default_token_file() -> Path:
    """Default token path: ``<repo>/rl/runs/bridge-token.txt``."""

    return _repo_root() / "rl" / "runs" / "bridge-token.txt"


DEFAULT_TOKEN_FILE = default_token_file()


def _read_token_file(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise EnvConfigError(
            f"RL bridge token file not found: {path} (token values are never printed)"
        ) from exc
    except OSError as exc:
        raise EnvConfigError(
            f"cannot read RL bridge token file {path}: {exc.strerror or exc}"
        ) from exc
    token = raw.strip()
    if not token:
        raise EnvConfigError(f"RL bridge token file is empty: {path}")
    return _validate_token_text(token, source=f"file {path}")


def _validate_token_text(token: str, *, source: str) -> str:
    if not isinstance(token, str):
        raise EnvConfigError(f"RL bridge token from {source} must be a string")
    if not token:
        raise EnvConfigError(f"RL bridge token from {source} is empty")
    if len(token) > 512:
        raise EnvConfigError(f"RL bridge token from {source} is too long")
    for char in token:
        code = ord(char)
        if code < 0x21 or code > 0x7E:
            raise EnvConfigError(
                f"RL bridge token from {source} contains whitespace/non-printable characters"
            )
    return token


def resolve_token(
    token: str | None = None,
    token_file: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    default_file: str | os.PathLike[str] | None = None,
) -> str:
    """Resolve the bridge token using the documented precedence.

    explicit ``token`` > ``MC_RL_TOKEN`` > explicit ``token_file`` >
    ``MC_RL_TOKEN_FILE`` > ``<repo>/rl/runs/bridge-token.txt``.

    Error messages only mention paths/sources, never token values.
    """

    env = os.environ if environ is None else environ

    if token is not None:
        return _validate_token_text(token.strip(), source="explicit token")

    env_token = (env.get(_TOKEN_ENV) or "").strip()
    if env_token:
        return _validate_token_text(env_token, source=_TOKEN_ENV)

    if token_file is not None:
        return _read_token_file(Path(token_file).expanduser())

    env_file = (env.get(_TOKEN_FILE_ENV) or "").strip()
    if env_file:
        return _read_token_file(Path(env_file).expanduser())

    fallback = Path(default_file).expanduser() if default_file is not None else default_token_file()
    return _read_token_file(fallback)


# Spec wording uses ``load_token``; keep both names for callers.
load_token = resolve_token


def validate_base_url(base_url: str) -> str:
    """Validate and normalize the bridge base URL.

    Only loopback ``http://`` roots are accepted: no userinfo, query, fragment,
    non-root path or remote host.  A hostname is *not* resolved, so an
    arbitrary DNS name cannot silently point at the bridge.
    """

    if not isinstance(base_url, str) or not base_url.strip():
        raise EnvConfigError("base_url must be a non-empty string")
    candidate = base_url.strip()
    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError as exc:
        raise EnvConfigError(f"invalid base_url {candidate!r}: {exc}") from exc

    if parsed.scheme.lower() != "http":
        raise EnvConfigError("base_url must use http:// (loopback bridge only)")
    if parsed.username is not None or parsed.password is not None:
        raise EnvConfigError("base_url must not contain userinfo")
    if parsed.query:
        raise EnvConfigError("base_url must not contain a query string")
    if parsed.fragment:
        raise EnvConfigError("base_url must not contain a fragment")
    if parsed.path not in ("", "/"):
        raise EnvConfigError("base_url path must be the root '/'")
    host = parsed.hostname
    if not host:
        raise EnvConfigError("base_url must contain a host")
    try:
        address = ipaddress.ip_address(host)
        loopback = address.is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if not loopback:
        raise EnvConfigError("base_url host must be loopback (127.0.0.1, ::1 or localhost)")
    if port is not None and not (1 <= port <= 65535):
        raise EnvConfigError("base_url port must be between 1 and 65535")

    display_host = f"[{host}]" if ":" in host else host
    return f"http://{display_host}" + (f":{port}" if port is not None else "")


def _validate_stage(stage: Any) -> str:
    if stage not in _ALLOWED_STAGES:
        raise EnvConfigError(f"stage must be one of {_ALLOWED_STAGES}, got {stage!r}")
    return stage


def _validate_task(task: Any) -> str:
    if task not in TASKS:
        raise EnvConfigError(f"task must be one of {TASKS}, got {task!r}")
    return task


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise EnvConfigError(f"seed must be an integer, got {type(seed).__name__}")
    value = int(seed)
    if value < 0 or value > MAX_SEED:
        raise EnvConfigError(f"seed must be in [0, 2**53-1], got {value}")
    return value


def _validate_client_id(client_id: Any) -> str:
    if not isinstance(client_id, str) or not _CLIENT_ID_RE.fullmatch(client_id):
        raise EnvConfigError(
            "X-Training-Client must be 8..128 characters from [A-Za-z0-9_-]"
        )
    return client_id


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_observation(payload: Any, size: int = OBSERVATION_SIZE) -> np.ndarray:
    if not isinstance(payload, (list, tuple)) or len(payload) != size:
        raise EnvProtocolError(
            f"observation must be a list of {size} numbers, got {type(payload).__name__}"
        )
    try:
        raw = np.asarray(payload)
    except (TypeError, ValueError) as exc:
        raise EnvProtocolError(f"observation is not numeric: {exc}") from exc
    if raw.shape != (size,):
        raise EnvProtocolError(f"observation shape must be ({size},), got {raw.shape}")
    if not np.issubdtype(raw.dtype, np.number):
        raise EnvProtocolError(f"observation dtype must be numeric, got {raw.dtype}")
    obs = raw.astype(np.float32, copy=True)
    if not np.all(np.isfinite(obs)):
        raise EnvProtocolError("observation contains non-finite values")
    if np.any(obs < -1.0 - _OBS_TOLERANCE) or np.any(obs > 1.0 + _OBS_TOLERANCE):
        raise EnvProtocolError("observation values must lie in [-1, 1]")
    return obs


def _validate_reward(payload: Any) -> float:
    if isinstance(payload, bool) or not isinstance(payload, (int, float)):
        raise EnvProtocolError(f"reward must be a real number, got {type(payload).__name__}")
    value = float(payload)
    if not math.isfinite(value):
        raise EnvProtocolError("reward must be finite")
    return value


def _validate_flag(payload: Any, name: str) -> bool:
    if type(payload) is not bool:  # noqa: E721 - deliberately reject 0/1/np.bool_
        raise EnvProtocolError(f"{name} must be a JSON boolean, got {type(payload).__name__}")
    return payload


def _decode_json_object(response: httpx.Response, *, what: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise EnvProtocolError(f"{what} response is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise EnvProtocolError(f"{what} response must be a JSON object")
    return payload


class MinecraftEnv(gym.Env):
    """Gymnasium environment backed by the isolated Node RL bridge.

    Parameters
    ----------
    base_url:
        Loopback root URL, e.g. ``http://127.0.0.1:8890``.
    token / token_file:
        Optional explicit credentials.  Resolution follows
        :func:`resolve_token`; token values are never logged.
    timeout:
        Per-request timeout in seconds (default 15).
    transport:
        Optional :class:`httpx.BaseTransport` hook used by tests
        (``httpx.MockTransport``); production code leaves it ``None``.
    seed:
        Initial seed for derived episode seeds when ``reset(seed=None)``.
    stage:
        Default reset stage (``stationary`` or ``pursuit``).
    """

    metadata = {"render_modes": []}
    feature_names = list(FEATURE_NAMES)
    featureNames = list(FEATURE_NAMES)
    protocol_version = PROTOCOL_VERSION
    action_nvec = list(ACTION_NVEC)
    actionNvec = list(ACTION_NVEC)
    observationSize = OBSERVATION_SIZE
    observation_size = OBSERVATION_SIZE

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8890",
        *,
        token: str | None = None,
        token_file: str | os.PathLike[str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
        seed: int | None = None,
        stage: str = "stationary",
        task: str = DEFAULT_TASK,
        opponent: str = "zombie",
        loadout: Mapping[str, Any] | None = None,
        environ: Mapping[str, str] | None = None,
        default_file: str | os.PathLike[str] | None = None,
        client_id: str | None = None,
    ) -> None:
        super().__init__()
        self.base_url = validate_base_url(base_url)
        self._stage_default = _validate_stage(stage)
        self._task_default = _validate_task(task)
        if opponent not in (*COMBAT_OPPONENTS, "mixed"):
            raise EnvConfigError(f"opponent must be one of {(*COMBAT_OPPONENTS, 'mixed')}")
        self._opponent_default = opponent
        self._loadout_default = _validate_combat_loadout(loadout or DEFAULT_COMBAT_LOADOUT)
        self._episode_loadout: dict[str, Any] | None = None
        self._observation_size = (
            COMBAT_OBSERVATION_SIZE if self._task_default == "combat" else OBSERVATION_SIZE
        )
        self.feature_names = list(
            COMBAT_FEATURE_NAMES if self._task_default == "combat" else FEATURE_NAMES
        )
        self.featureNames = list(self.feature_names)
        self._action_nvec = (
            ACTION_NVEC_COMBAT if self._task_default == "combat" else ACTION_NVEC
        )
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise EnvConfigError("timeout must be a positive number of seconds")
        self.timeout_seconds = float(timeout)
        self._token = resolve_token(
            token, token_file, environ=environ, default_file=default_file
        )
        self.client_id = _validate_client_id(client_id) if client_id is not None else uuid.uuid4().hex

        if seed is not None:
            seed = _validate_seed(seed)
            self._np_random, self._np_random_seed = seeding.np_random(seed)
        else:
            self._np_random = None
            self._np_random_seed = None

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._observation_size,),
            dtype=np.float32,
        )
        self.action_space = spaces.MultiDiscrete(
            np.asarray(self._action_nvec, dtype=np.int64), dtype=np.int64
        )
        # The Gymnasium seeding convention seeds the action space too; keep the
        # sampling spaces reproducible for diagnostics/random baselines.
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout_seconds),
            trust_env=False,
            follow_redirects=False,
            transport=transport,
            headers={"User-Agent": "mc-rl/0.1"},
        )

        self._episode_id: str | None = None
        self._last_step_id: int | None = 0
        self._episode_stage: str | None = None
        self._episode_task: str | None = None
        self._episode_opponent: str | None = None
        self._episode_seed: int | None = None
        self._episode_finished = False
        self._last_transition_info: dict[str, Any] | None = None
        self._faulted = False
        self._closed = False
        self._stop_attempted = False
        self.last_stop_error: BaseException | None = None

    # ------------------------------------------------------------------ props
    @property
    def stage(self) -> str:
        return self._episode_stage or self._stage_default

    @property
    def task(self) -> str:
        return self._episode_task or self._task_default

    @property
    def opponent(self) -> str | None:
        return self._episode_opponent

    @property
    def loadout(self) -> dict[str, Any] | None:
        return self._episode_loadout

    @property
    def observation_size(self) -> int:
        return self._observation_size

    @property
    def episode_id(self) -> str | None:
        return self._episode_id

    @property
    def episode_seed(self) -> int | None:
        return self._episode_seed

    @property
    def last_step_id(self) -> int | None:
        return self._last_step_id

    @property
    def last_transition_info(self) -> dict[str, Any] | None:
        return dict(self._last_transition_info) if self._last_transition_info else None

    @property
    def faulted(self) -> bool:
        return self._faulted

    @property
    def closed(self) -> bool:
        return self._closed

    def __repr__(self) -> str:  # token deliberately omitted
        return (
            f"MinecraftEnv(base_url={self.base_url!r}, stage={self.stage!r}, "
            f"episode_id={self._episode_id!r}, faulted={self._faulted}, closed={self._closed})"
        )

    # --------------------------------------------------------------- internals
    def _headers(self, *, post: bool) -> dict[str, str]:
        headers = {"X-Training-Token": self._token, "Accept": "application/json"}
        if post:
            headers["X-Training-Client"] = self.client_id
        return headers

    def _ensure_usable(self) -> None:
        if self._closed:
            raise EnvClosedError("environment is closed")
        if self._faulted:
            raise EnvFaultedError(
                "environment is permanently faulted after an unknown step effect; "
                "create a new MinecraftEnv"
            )

    def _encode_body(self, payload: dict[str, Any]) -> dict[str, Any]:
        # The server rejects bodies over 8192 bytes; fail locally with a useful
        # error instead of sending something the bridge will refuse.
        import json

        encoded = json.dumps(payload, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > _MAX_BODY_BYTES:
            raise EnvConfigError("request body exceeds the 8192-byte bridge limit")
        return payload

    def _stop_best_effort(self) -> None:
        if self._stop_attempted:
            return
        self._stop_attempted = True
        try:
            response = self._http.post(
                "/stop", json={}, headers=self._headers(post=True)
            )
            if response.status_code >= 400:
                self.last_stop_error = EnvTransportError(
                    f"best-effort /stop failed with HTTP {response.status_code}"
                )
        except BaseException as exc:  # noqa: BLE001 - stop must never mask the unknown outcome
            self.last_stop_error = exc

    def _unknown_step_effect(
        self,
        detail: str,
        cause: BaseException,
        *,
        error_type: type[EnvProtocolError] | type[EnvTransportError] = EnvTransportError,
    ) -> None:
        self._stop_best_effort()
        self._faulted = True
        message = (
            f"step outcome unknown ({detail}); this MinecraftEnv is permanently faulted "
            "and must not be retried; create a new environment"
        )
        raise error_type(message) from cause

    def _request_health(self) -> httpx.Response:
        try:
            return self._http.get("/health", headers=self._headers(post=False))
        except httpx.TimeoutException as exc:
            raise EnvTransportError("GET /health timed out") from exc
        except httpx.HTTPError as exc:
            raise EnvTransportError(f"GET /health failed: {exc.__class__.__name__}") from exc

    # ------------------------------------------------------------------- gym API
    def check_health(self, *, strict_features: bool = False) -> dict[str, Any]:
        """GET and validate ``/health``.

        The four protocol fields (``protocolVersion``, ``observationSize``,
        ``actionNvec``, ``actionTicks``) and ``ready`` are verified.  Other
        fields are parsed and returned.  ``featureNames`` is only compared
        exactly when ``strict_features=True`` (demonstration collection), per
        spec 10.7.
        """

        self._ensure_usable()
        response = self._request_health()
        if response.status_code in (401, 403):
            raise EnvAuthError(
                f"bridge rejected the training token (HTTP {response.status_code})"
            )
        if response.status_code >= 400:
            raise EnvTransportError(f"GET /health failed with HTTP {response.status_code}")
        payload = _decode_json_object(response, what="health")

        required = (
            "protocolVersion",
            "ready",
            "fullReady",
            "observationSize",
            "actionNvec",
            "actionTicks",
            "actionTickMode",
            "featureNames",
            "ownerActive",
            "server",
            "isolated",
            "reason",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise EnvProtocolError(f"health response is missing fields: {', '.join(missing)}")

        if payload["protocolVersion"] != PROTOCOL_VERSION:
            raise EnvProtocolError(
                f"protocolVersion mismatch: expected {PROTOCOL_VERSION!r}, "
                f"got {payload['protocolVersion']!r}"
            )
        if not _is_int(payload["observationSize"]) or payload["observationSize"] != OBSERVATION_SIZE:
            raise EnvProtocolError(
                f"observationSize must be {OBSERVATION_SIZE}, got {payload['observationSize']!r}"
            )
        nvec = payload["actionNvec"]
        if not isinstance(nvec, (list, tuple)) or len(nvec) != len(ACTION_NVEC):
            raise EnvProtocolError(f"actionNvec must be {list(ACTION_NVEC)}, got {nvec!r}")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in nvec):
            raise EnvProtocolError("actionNvec must contain integers")
        if list(nvec) != list(ACTION_NVEC):
            raise EnvProtocolError(f"actionNvec mismatch: expected {list(ACTION_NVEC)}, got {list(nvec)}")
        if not _is_int(payload["actionTicks"]) or payload["actionTicks"] != 4:
            raise EnvProtocolError(f"actionTicks must be 4, got {payload['actionTicks']!r}")
        if type(payload["ready"]) is not bool:
            raise EnvProtocolError("health.ready must be a boolean")
        if payload["ready"] is not True:
            raise EnvNotReadyError("bridge reports ready=false; refusing to use it")

        feature_names = payload["featureNames"]
        if not isinstance(feature_names, (list, tuple)) or any(
            not isinstance(name, str) for name in feature_names
        ):
            raise EnvProtocolError("health.featureNames must be a list of strings")
        if strict_features and self._task_default != "combat" and list(feature_names) != list(FEATURE_NAMES):
            raise EnvProtocolError(
                "health.featureNames does not match the 32-feature contract in order"
            )
        if not isinstance(payload["actionTickMode"], str):
            raise EnvProtocolError("health.actionTickMode must be a string")
        if type(payload["fullReady"]) is not bool:
            raise EnvProtocolError("health.fullReady must be a boolean")
        if type(payload["isolated"]) is not bool:
            raise EnvProtocolError("health.isolated must be a boolean")

        tasks = payload.get("tasks")
        if self._task_default == "combat":
            if not isinstance(tasks, (list, tuple)):
                raise EnvProtocolError("health.tasks must list the combat task")
            combat = next((item for item in tasks if isinstance(item, dict) and item.get("id") == "combat"), None)
            if combat is None:
                raise EnvProtocolError("health.tasks is missing the combat task")
            if combat.get("observationSize") != COMBAT_OBSERVATION_SIZE:
                raise EnvProtocolError(
                    f"combat observationSize must be {COMBAT_OBSERVATION_SIZE}, "
                    f"got {combat.get('observationSize')!r}"
                )
            if list(combat.get("actionNvec") or []) != list(ACTION_NVEC_COMBAT):
                raise EnvProtocolError(
                    f"combat actionNvec must be {list(ACTION_NVEC_COMBAT)}"
                )
        result = dict(payload)
        result["featureNames"] = list(feature_names)
        return result

    def reset(
        self,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode and return ``(observation, info)``.

        An explicit seed is sent verbatim (``int(seed)``, JS-safe integer).
        Without a seed, a fresh seed is drawn from this environment's
        ``np_random`` in ``[0, 2**31)``; a fixed literal is never reused.
        """

        self._ensure_usable()
        if options is None:
            options = {}
        if not isinstance(options, Mapping):
            raise EnvConfigError("reset options must be a mapping")
        unknown = set(options) - {"stage", "task", "opponent", "loadout"}
        if unknown:
            raise EnvConfigError(f"unsupported reset options: {', '.join(sorted(unknown))}")
        task = _validate_task(options.get("task", self._task_default))
        opponent: str | None = None
        if task == "duel":
            stage = _validate_stage(options.get("stage", self._stage_default))
            if options.get("opponent") is not None:
                raise EnvConfigError("opponent is only valid for the combat task")
        elif task == "combat":
            if options.get("stage") is not None:
                raise EnvConfigError("stage is only valid for the duel task")
            stage = "pursuit"
            requested = options.get("opponent", self._opponent_default)
            if requested == "mixed":
                opponent = str(self.np_random.choice(COMBAT_OPPONENTS))
            else:
                opponent = requested
            if opponent not in COMBAT_OPPONENTS:
                raise EnvConfigError(f"opponent must be one of {COMBAT_OPPONENTS}")
            loadout = _validate_combat_loadout(options.get("loadout", self._loadout_default))
        else:
            if options.get("stage") is not None:
                raise EnvConfigError("stage is only valid for the duel task")
            if options.get("opponent") is not None:
                raise EnvConfigError("opponent is only valid for the combat task")
            stage = self._stage_default

        if seed is not None:
            episode_seed = _validate_seed(seed)
            super().reset(seed=episode_seed)
        else:
            episode_seed = int(self.np_random.integers(0, 1 << 31))
        self.action_space.seed(episode_seed)
        self.observation_space.seed(episode_seed)

        self._episode_loadout = loadout if task == "combat" else None
        body: dict[str, Any] = {"seed": episode_seed, "task": task}
        if task == "duel":
            body["stage"] = stage
        elif task == "combat":
            body["opponent"] = opponent
            body["loadout"] = loadout
        try:
            response = self._http.post(
                "/reset", json=body, headers=self._headers(post=True)
            )
        except httpx.TimeoutException as exc:
            raise EnvTransportError("POST /reset timed out; no episode state was recorded") from exc
        except httpx.HTTPError as exc:
            raise EnvTransportError(
                f"POST /reset failed: {exc.__class__.__name__}"
            ) from exc

        if response.status_code == 409:
            raise EnvConflictError("bridge refused reset with HTTP 409 (owner conflict)")
        if response.status_code in (401, 403):
            raise EnvAuthError(
                f"bridge rejected the training token (HTTP {response.status_code})"
            )
        if response.status_code >= 400:
            raise EnvTransportError(f"POST /reset failed with HTTP {response.status_code}")

        try:
            payload = _decode_json_object(response, what="reset")
            if "observation" not in payload or "info" not in payload:
                raise EnvProtocolError("reset response must contain observation and info")
            obs = _validate_observation(payload["observation"], self._observation_size)
            info = payload["info"]
            if not isinstance(info, dict):
                raise EnvProtocolError("reset info must be a JSON object")
            episode_id = info.get("episodeId")
            if not isinstance(episode_id, str) or not episode_id:
                raise EnvProtocolError("reset info.episodeId must be a non-empty string")
            step_id = info.get("stepId")
            if not _is_int(step_id) or step_id != 0:
                raise EnvProtocolError(f"reset info.stepId must be 0, got {step_id!r}")
            echoed_stage = info.get("stage")
            if echoed_stage is not None and echoed_stage != stage:
                raise EnvProtocolError(
                    f"reset info.stage mismatch: requested {stage!r}, got {echoed_stage!r}"
                )
            echoed_task = info.get("task")
            if echoed_task is not None and echoed_task != task:
                raise EnvProtocolError(
                    f"reset info.task mismatch: requested {task!r}, got {echoed_task!r}"
                )
        except EnvProtocolError:
            # The bridge may already have started a different episode; the old
            # local identifiers can no longer be trusted.  Keep the env usable
            # (a later reset can recover) but require a fresh reset.
            self._episode_id = None
            self._last_step_id = 0
            self._episode_stage = None
            self._episode_task = None
            self._episode_seed = None
            self._episode_finished = True
            self._last_transition_info = None
            raise

        self._episode_id = episode_id
        self._last_step_id = 0
        self._episode_stage = stage
        self._episode_task = task
        self._episode_opponent = opponent
        self._episode_seed = episode_seed
        self._episode_finished = False
        self._last_transition_info = None
        return obs, info

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Send one action and return ``(obs, reward, terminated, truncated, info)``.

        The action is validated locally against ``MultiDiscrete([3,3,5,3,2,2])``
        before any HTTP request.  The client never retries a step: transport
        failures/timeouts and unexpected HTTP statuses fault this instance
        permanently after a best-effort ``/stop``.
        """

        self._ensure_usable()
        if self._episode_id is None:
            raise EnvProtocolError("reset() must succeed before step()")
        if self._episode_finished:
            raise EnvProtocolError("episode already finished; call reset() before stepping again")

        action_array = self._validate_action(action)
        expected_step_id = int(self._last_step_id or 0) + 1
        body = self._encode_body(
            {
                "episodeId": self._episode_id,
                "stepId": expected_step_id,
                "action": [int(v) for v in action_array],
            }
        )

        try:
            response = self._http.post(
                "/step", json=body, headers=self._headers(post=True)
            )
        except httpx.TimeoutException as exc:
            self._unknown_step_effect("HTTP timeout", exc)
            raise AssertionError("unreachable")  # pragma: no cover
        except httpx.HTTPError as exc:
            self._unknown_step_effect(f"transport error {exc.__class__.__name__}", exc)
            raise AssertionError("unreachable")  # pragma: no cover

        if response.status_code == 409:
            # Explicit server-side rejection: no action was applied and the
            # legal episode remains intact.  Surface, do not fault/retry.
            raise EnvConflictError(
                "bridge rejected step with HTTP 409 (conflicting/duplicate stepId or stale episode)"
            )
        if response.status_code >= 400:
            self._unknown_step_effect(f"HTTP {response.status_code}", EnvTransportError("http error"))
            raise AssertionError("unreachable")  # pragma: no cover

        try:
            payload = _decode_json_object(response, what="step")
            result = self._validate_step_payload(payload, expected_step_id)
        except EnvProtocolError as exc:
            # The action already reached the server; a malformed response also
            # leaves the exact world effect unknown, so fault the instance.
            self._unknown_step_effect("invalid step response", exc, error_type=EnvProtocolError)
            raise AssertionError("unreachable")  # pragma: no cover

        obs, reward, terminated, truncated, info = result
        self._last_step_id = expected_step_id
        self._last_transition_info = dict(info)
        if terminated or truncated:
            self._episode_finished = True
        return obs, reward, terminated, truncated, info

    def _validate_action(self, action: Any) -> np.ndarray:
        try:
            raw = np.asarray(action)
        except (TypeError, ValueError) as exc:
            raise EnvProtocolError(f"action is not array-like: {exc}") from exc
        if raw.shape != (len(self._action_nvec),):
            raise EnvProtocolError(
                f"action shape must be ({len(self._action_nvec)},), got {raw.shape}"
            )
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise EnvProtocolError(f"action dtype must be integer, got {raw.dtype}")
        values = raw.astype(np.int64)
        if np.any(values < 0) or np.any(values >= np.asarray(self._action_nvec, dtype=np.int64)):
            raise EnvProtocolError(
                f"action {values.tolist()} outside MultiDiscrete({list(self._action_nvec)})"
            )
        return values

    def _validate_step_payload(
        self, payload: dict[str, Any], expected_step_id: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        for key in ("observation", "reward", "terminated", "truncated", "info"):
            if key not in payload:
                raise EnvProtocolError(f"step response missing {key!r}")
        obs = _validate_observation(payload["observation"], self._observation_size)
        reward = _validate_reward(payload["reward"])
        terminated = _validate_flag(payload["terminated"], "terminated")
        truncated = _validate_flag(payload["truncated"], "truncated")
        if terminated and truncated:
            raise EnvProtocolError("terminated and truncated cannot both be true")
        info = payload["info"]
        if not isinstance(info, dict):
            raise EnvProtocolError("step info must be a JSON object")
        episode_id = info.get("episodeId")
        if episode_id != self._episode_id:
            raise EnvProtocolError(
                f"step info.episodeId mismatch: expected {self._episode_id!r}, got {episode_id!r}"
            )
        step_id = info.get("stepId")
        if not _is_int(step_id):
            raise EnvProtocolError("step info.stepId must be an integer")
        if step_id != expected_step_id:
            raise EnvProtocolError(
                f"step info.stepId mismatch: expected {expected_step_id}, got {step_id}"
            )
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Release the bridge owner best-effort and close the HTTP client.

        Never raises.  Does not stop the Node bridge or the Java server.
        """

        if self._closed:
            return
        self._closed = True
        try:
            if not self._faulted or not self._stop_attempted:
                self._stop_best_effort()
        finally:
            try:
                self._http.close()
            except BaseException:
                pass
