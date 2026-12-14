"""SQLite Companion Memory v3 & Freshness-Aware Resource Ledger.

Stores cross-session companion knowledge in ``planner/runs/world.db`` (or
``:memory:`` in tests) across four layers:
  L1. Spatial & Resource Ledger:
      - ``home``: base / shelter coordinates
      - ``chests``: container coordinates + last observed item snapshot + timestamp
      - ``pois``: crafting tables, furnaces, beds, caves, villages, etc.
      - ``death_records``: exact death coordinates + lost items + 300s recovery window
  L2. Short-Term Working Memory & Timed Commitments:
      - ``commitments``: async furnace smelting, deferred tasks, follow-ups
  L3. Dual-Horizon Goals:
      - ``goals``: ``short_term`` (TTL) and ``long_term`` (cross-session persistent)
  L4. Selective Episodic & Preference Memory:
      - ``preferences``: key-value settings (autonomy, etc.)
      - ``episodic_memories``: deduplicated preferences, standing orders,
        notable world observations and co-op events with salience & decay.

Freshness contract (zero fabrication):
  Every chest query carries ``fresh: bool`` and ``age_s``. Snapshots older than
  ``FRESH_TTL_S`` (5 min) are explicitly rendered as approximate ("大概有，需确认").
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

FRESH_TTL_S = 300.0
DEATH_DESPAWN_WINDOW_S = 300.0
DEFAULT_SHORT_GOAL_TTL_S = 1800.0
MAX_ACTIVE_SHORT_GOALS = 2
DEFAULT_EVENT_TTL_S = 86400.0
DEFAULT_PROMPT_MAX_CHARS = 280


@dataclass(frozen=True)
class ChestRecord:
    pos_key: str
    x: int
    y: int
    z: int
    dimension: str
    items: list[dict[str, Any]]
    updated_at: float

    def is_fresh(self, now: float, ttl_s: float = FRESH_TTL_S) -> bool:
        return (now - self.updated_at) <= ttl_s


@dataclass(frozen=True)
class PoiRecord:
    kind: str
    label: str
    x: float
    y: float
    z: float
    dimension: str
    updated_at: float


@dataclass(frozen=True)
class DeathRecord:
    id: int
    x: float
    y: float
    z: float
    dimension: str
    cause: str
    items: list[dict[str, Any]]
    died_at: float
    despawn_deadline: float
    status: str

    def remaining_s(self, now: float) -> float:
        return max(0.0, self.despawn_deadline - now)


@dataclass(frozen=True)
class CommitmentRecord:
    id: str
    kind: str
    summary: str
    x: float | None
    y: float | None
    z: float | None
    dimension: str
    payload: dict[str, Any]
    created_at: float
    due_at: float
    expires_at: float
    status: str

    def remaining_s(self, now: float) -> float:
        return max(0.0, self.due_at - now)


@dataclass(frozen=True)
class GoalRecord:
    id: str
    horizon: str  # "short_term" | "long_term"
    title: str
    detail: str
    status: str
    priority: int
    created_at: float
    updated_at: float
    expires_at: float | None


@dataclass(frozen=True)
class EpisodicMemoryRecord:
    id: int
    category: str  # "preference" | "standing_order" | "observation" | "event"
    key: str
    summary: str
    x: float | None
    y: float | None
    z: float | None
    dimension: str | None
    salience: float
    hit_count: int
    created_at: float
    updated_at: float
    expires_at: float | None


def _pos_key(x: int, y: int, z: int, dimension: str) -> str:
    return f"{dimension}:{x},{y},{z}"


def _age_label_zh(age_s: float) -> str:
    if age_s < 60:
        return "刚刚"
    mins = max(1, int(round(age_s / 60.0)))
    return f"约{mins}分钟前"


def _dist3(ax: float, ay: float, az: float, bx: float, by: float, bz: float) -> float:
    return math.hypot(ax - bx, ay - by, az - bz)


def _bot_pos_and_dim(
    observation: Mapping[str, Any] | None,
) -> tuple[tuple[float, float, float] | None, str]:
    if not isinstance(observation, Mapping):
        return None, "overworld"
    bot = observation.get("bot")
    if not isinstance(bot, Mapping):
        return None, "overworld"
    dim = str(bot.get("dimension") or "overworld")
    pos = bot.get("position")
    if isinstance(pos, Mapping):
        x, y, z = pos.get("x"), pos.get("y"), pos.get("z")
        if all(isinstance(v, (int, float)) for v in (x, y, z)):
            return (float(x), float(y), float(z)), dim
    return None, dim


class WorldMemory:
    """Thread-safe lightweight SQLite store for Companion Memory v3."""

    def __init__(self, path: str | Path = ":memory:", *, clock=time.time) -> None:
        self._path = str(path)
        self._clock = clock
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS home (
                    key TEXT PRIMARY KEY,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    z REAL NOT NULL,
                    dimension TEXT NOT NULL,
                    label TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chests (
                    pos_key TEXT PRIMARY KEY,
                    x INTEGER NOT NULL,
                    y INTEGER NOT NULL,
                    z INTEGER NOT NULL,
                    dimension TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pois (
                    poi_key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    z REAL NOT NULL,
                    dimension TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS death_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    z REAL NOT NULL,
                    dimension TEXT NOT NULL,
                    cause TEXT NOT NULL DEFAULT '',
                    items_json TEXT NOT NULL DEFAULT '[]',
                    died_at REAL NOT NULL,
                    despawn_deadline REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active'
                );
                CREATE TABLE IF NOT EXISTS commitments (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    x REAL,
                    y REAL,
                    z REAL,
                    dimension TEXT NOT NULL DEFAULT 'overworld',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    due_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                );
                CREATE TABLE IF NOT EXISTS goals (
                    id TEXT PRIMARY KEY,
                    horizon TEXT NOT NULL,
                    title TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    priority INTEGER NOT NULL DEFAULT 50,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    expires_at REAL
                );
                CREATE TABLE IF NOT EXISTS episodic_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    key TEXT NOT NULL UNIQUE,
                    summary TEXT NOT NULL,
                    x REAL,
                    y REAL,
                    z REAL,
                    dimension TEXT,
                    salience REAL NOT NULL DEFAULT 0.6,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    expires_at REAL
                );
                """
            )

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    # -- L1: home -----------------------------------------------------------
    def set_home(
        self,
        x: float,
        y: float,
        z: float,
        *,
        dimension: str = "overworld",
        label: str = "基地",
        now: float | None = None,
    ) -> None:
        ts = self._clock() if now is None else float(now)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO home (key, x, y, z, dimension, label, updated_at)
                VALUES ('main', ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    x=excluded.x, y=excluded.y, z=excluded.z,
                    dimension=excluded.dimension, label=excluded.label,
                    updated_at=excluded.updated_at
                """,
                (float(x), float(y), float(z), dimension, label, ts),
            )

    def get_home(self) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM home WHERE key='main'").fetchone()
        if row is None:
            return None
        return {
            "x": float(row["x"]),
            "y": float(row["y"]),
            "z": float(row["z"]),
            "dimension": str(row["dimension"]),
            "label": str(row["label"]),
            "updatedAt": float(row["updated_at"]),
        }

    # -- L1: chests ---------------------------------------------------------
    def record_chest_snapshot(
        self,
        x: int,
        y: int,
        z: int,
        items: Sequence[Mapping[str, Any]],
        *,
        dimension: str = "overworld",
        now: float | None = None,
    ) -> ChestRecord:
        ts = self._clock() if now is None else float(now)
        ix, iy, iz = int(round(x)), int(round(y)), int(round(z))
        cleaned: list[dict[str, Any]] = []
        for entry in items:
            if not isinstance(entry, Mapping):
                continue
            name = entry.get("name")
            count = entry.get("count")
            if isinstance(name, str) and name and isinstance(count, int) and count > 0:
                cleaned.append({"name": name, "count": count})
        key = _pos_key(ix, iy, iz, dimension)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO chests (pos_key, x, y, z, dimension, snapshot_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pos_key) DO UPDATE SET
                    snapshot_json=excluded.snapshot_json,
                    updated_at=excluded.updated_at
                """,
                (key, ix, iy, iz, dimension, json.dumps(cleaned, ensure_ascii=False), ts),
            )
        return ChestRecord(
            pos_key=key, x=ix, y=iy, z=iz, dimension=dimension, items=cleaned, updated_at=ts
        )

    def list_chests(self, *, dimension: str | None = None) -> list[ChestRecord]:
        if dimension:
            rows = self._conn.execute(
                "SELECT * FROM chests WHERE dimension=? ORDER BY updated_at DESC", (dimension,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM chests ORDER BY updated_at DESC").fetchall()
        out: list[ChestRecord] = []
        for row in rows:
            try:
                items = json.loads(str(row["snapshot_json"]))
            except Exception:
                items = []
            out.append(
                ChestRecord(
                    pos_key=str(row["pos_key"]),
                    x=int(row["x"]),
                    y=int(row["y"]),
                    z=int(row["z"]),
                    dimension=str(row["dimension"]),
                    items=items if isinstance(items, list) else [],
                    updated_at=float(row["updated_at"]),
                )
            )
        return out

    def query_item_in_chests(
        self, item_name: str, *, now: float | None = None, ttl_s: float = FRESH_TTL_S
    ) -> dict[str, Any]:
        ts = self._clock() if now is None else float(now)
        target = (item_name or "").strip().lower().split(":")[-1]
        total = 0
        all_fresh = True
        matches: list[dict[str, Any]] = []
        for chest in self.list_chests():
            count = sum(
                int(entry.get("count") or 0)
                for entry in chest.items
                if isinstance(entry, Mapping) and str(entry.get("name") or "").lower() == target
            )
            if count <= 0:
                continue
            fresh = chest.is_fresh(ts, ttl_s)
            if not fresh:
                all_fresh = False
            total += count
            matches.append(
                {
                    "pos": (chest.x, chest.y, chest.z),
                    "count": count,
                    "fresh": fresh,
                    "ageS": max(0.0, ts - chest.updated_at),
                }
            )
        return {
            "item": target,
            "total": total,
            "fresh": all_fresh if matches else True,
            "matches": matches,
        }

    def format_chest_item_zh(
        self, item_name: str, *, now: float | None = None, ttl_s: float = FRESH_TTL_S
    ) -> str | None:
        """Honest freshness-aware summary of a chest item (never fabricates stale certainty)."""
        res = self.query_item_in_chests(item_name, now=now, ttl_s=ttl_s)
        if res["total"] <= 0:
            return None
        newest_age = min(m["ageS"] for m in res["matches"])
        age_text = _age_label_zh(newest_age)
        if res["fresh"]:
            return f"已知箱子里有 {res['total']} 个 {res['item']}（{age_text}确认）"
        return f"已知箱子里大概有 {res['total']} 个 {res['item']}（{age_text}记录，可能需要再去确认）"

    # -- L1: POIs & preferences ---------------------------------------------
    def record_poi(
        self,
        kind: str,
        label: str,
        x: float,
        y: float,
        z: float,
        *,
        dimension: str = "overworld",
        now: float | None = None,
    ) -> None:
        ts = self._clock() if now is None else float(now)
        key = f"{kind}:{dimension}:{int(round(x))},{int(round(y))},{int(round(z))}"
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO pois (poi_key, kind, label, x, y, z, dimension, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(poi_key) DO UPDATE SET
                    label=excluded.label, updated_at=excluded.updated_at
                """,
                (key, kind, label, float(x), float(y), float(z), dimension, ts),
            )

    def list_pois(self, *, kind: str | None = None, limit: int = 10) -> list[PoiRecord]:
        if kind:
            rows = self._conn.execute(
                "SELECT * FROM pois WHERE kind=? ORDER BY updated_at DESC LIMIT ?", (kind, limit)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM pois ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            PoiRecord(
                kind=str(r["kind"]),
                label=str(r["label"]),
                x=float(r["x"]),
                y=float(r["y"]),
                z=float(r["z"]),
                dimension=str(r["dimension"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    def set_preference(self, key: str, value: str, *, now: float | None = None) -> None:
        ts = self._clock() if now is None else float(now)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO preferences (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, value, ts),
            )

    def get_preference(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute("SELECT value FROM preferences WHERE key=?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    # -- L1: death_records (corpse & drop recovery) -------------------------
    def record_death(
        self,
        x: float,
        y: float,
        z: float,
        *,
        dimension: str = "overworld",
        cause: str = "",
        items: Sequence[Mapping[str, Any]] = (),
        now: float | None = None,
        despawn_window_s: float = DEATH_DESPAWN_WINDOW_S,
    ) -> DeathRecord:
        ts = self._clock() if now is None else float(now)
        cleaned: list[dict[str, Any]] = []
        for entry in items:
            if not isinstance(entry, Mapping):
                continue
            name = entry.get("name")
            count = entry.get("count")
            if isinstance(name, str) and name and isinstance(count, int) and count > 0:
                cleaned.append({"name": name.split(":")[-1], "count": count})
        deadline = ts + max(30.0, float(despawn_window_s))
        with self._conn:
            # Mark older active deaths as expired/superseded when a newer death occurs
            self._conn.execute(
                "UPDATE death_records SET status='expired' WHERE status='active' AND despawn_deadline <= ?",
                (ts,),
            )
            cur = self._conn.execute(
                """
                INSERT INTO death_records (x, y, z, dimension, cause, items_json, died_at, despawn_deadline, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active')
                """,
                (
                    float(x),
                    float(y),
                    float(z),
                    dimension,
                    (cause or "")[:80],
                    json.dumps(cleaned, ensure_ascii=False),
                    ts,
                    deadline,
                ),
            )
            row_id = int(cur.lastrowid or 0)
        return DeathRecord(
            id=row_id,
            x=float(x),
            y=float(y),
            z=float(z),
            dimension=dimension,
            cause=(cause or "")[:80],
            items=cleaned,
            died_at=ts,
            despawn_deadline=deadline,
            status="active",
        )

    def get_active_death(
        self, *, now: float | None = None, allow_overdue_s: float = 600.0
    ) -> DeathRecord | None:
        """Return the latest active death record (auto-expiring very old records)."""
        ts = self._clock() if now is None else float(now)
        with self._conn:
            self._conn.execute(
                "UPDATE death_records SET status='expired' WHERE status='active' AND (despawn_deadline + ?) < ?",
                (float(allow_overdue_s), ts),
            )
        row = self._conn.execute(
            "SELECT * FROM death_records WHERE status='active' ORDER BY died_at DESC, id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        try:
            items = json.loads(str(row["items_json"]))
        except Exception:
            items = []
        return DeathRecord(
            id=int(row["id"]),
            x=float(row["x"]),
            y=float(row["y"]),
            z=float(row["z"]),
            dimension=str(row["dimension"]),
            cause=str(row["cause"]),
            items=items if isinstance(items, list) else [],
            died_at=float(row["died_at"]),
            despawn_deadline=float(row["despawn_deadline"]),
            status=str(row["status"]),
        )

    def mark_death_status(self, death_id: int, status: str) -> None:
        if status not in ("active", "recovered", "expired", "dismissed"):
            raise ValueError(f"invalid death status: {status}")
        with self._conn:
            self._conn.execute(
                "UPDATE death_records SET status=? WHERE id=?", (status, int(death_id))
            )

    def mark_death_recovered_near(
        self,
        x: float,
        y: float,
        z: float,
        *,
        dimension: str = "overworld",
        radius: float = 8.0,
        now: float | None = None,
    ) -> bool:
        death = self.get_active_death(now=now)
        if death is None or death.dimension != dimension:
            return False
        if _dist3(x, y, z, death.x, death.y, death.z) <= radius:
            self.mark_death_status(death.id, "recovered")
            return True
        return False

    # -- L2: short-term commitments (async furnace, deferred tasks) ---------
    def add_commitment(
        self,
        commitment_id: str,
        kind: str,
        summary: str,
        *,
        due_at: float,
        expires_at: float | None = None,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        dimension: str = "overworld",
        payload: Mapping[str, Any] | None = None,
        now: float | None = None,
    ) -> CommitmentRecord:
        ts = self._clock() if now is None else float(now)
        due = float(due_at)
        exp = float(expires_at) if expires_at is not None else max(due + 300.0, ts + 300.0)
        payload_dict = dict(payload) if isinstance(payload, Mapping) else {}
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO commitments (
                    id, kind, summary, x, y, z, dimension, payload_json,
                    created_at, due_at, expires_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
                ON CONFLICT(id) DO UPDATE SET
                    kind=excluded.kind,
                    summary=excluded.summary,
                    x=excluded.x, y=excluded.y, z=excluded.z,
                    dimension=excluded.dimension,
                    payload_json=excluded.payload_json,
                    due_at=excluded.due_at,
                    expires_at=excluded.expires_at,
                    status='pending'
                """,
                (
                    str(commitment_id),
                    str(kind),
                    summary.strip()[:120],
                    float(x) if x is not None else None,
                    float(y) if y is not None else None,
                    float(z) if z is not None else None,
                    dimension,
                    json.dumps(payload_dict, ensure_ascii=False),
                    ts,
                    due,
                    exp,
                ),
            )
        return CommitmentRecord(
            id=str(commitment_id),
            kind=str(kind),
            summary=summary.strip()[:120],
            x=float(x) if x is not None else None,
            y=float(y) if y is not None else None,
            z=float(z) if z is not None else None,
            dimension=dimension,
            payload=payload_dict,
            created_at=ts,
            due_at=due,
            expires_at=exp,
            status="pending",
        )

    def _row_to_commitment(self, row: sqlite3.Row) -> CommitmentRecord:
        try:
            payload = json.loads(str(row["payload_json"]))
        except Exception:
            payload = {}
        return CommitmentRecord(
            id=str(row["id"]),
            kind=str(row["kind"]),
            summary=str(row["summary"]),
            x=float(row["x"]) if row["x"] is not None else None,
            y=float(row["y"]) if row["y"] is not None else None,
            z=float(row["z"]) if row["z"] is not None else None,
            dimension=str(row["dimension"]),
            payload=payload if isinstance(payload, dict) else {},
            created_at=float(row["created_at"]),
            due_at=float(row["due_at"]),
            expires_at=float(row["expires_at"]),
            status=str(row["status"]),
        )

    def list_pending_commitments(
        self, *, now: float | None = None, limit: int = 8
    ) -> list[CommitmentRecord]:
        ts = self._clock() if now is None else float(now)
        with self._conn:
            self._conn.execute(
                "UPDATE commitments SET status='expired' WHERE status IN ('pending', 'triggered') AND expires_at < ?",
                (ts,),
            )
        rows = self._conn.execute(
            "SELECT * FROM commitments WHERE status='pending' ORDER BY due_at ASC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [self._row_to_commitment(r) for r in rows]

    def list_due_commitments(
        self, *, now: float | None = None, limit: int = 4
    ) -> list[CommitmentRecord]:
        ts = self._clock() if now is None else float(now)
        with self._conn:
            self._conn.execute(
                "UPDATE commitments SET status='expired' WHERE status IN ('pending', 'triggered') AND expires_at < ?",
                (ts,),
            )
        rows = self._conn.execute(
            "SELECT * FROM commitments WHERE status='pending' AND due_at <= ? ORDER BY due_at ASC LIMIT ?",
            (ts, int(limit)),
        ).fetchall()
        return [self._row_to_commitment(r) for r in rows]

    def mark_commitment_status(self, commitment_id: str, status: str) -> None:
        if status not in ("pending", "triggered", "done", "expired", "cancelled"):
            raise ValueError(f"invalid commitment status: {status}")
        with self._conn:
            self._conn.execute(
                "UPDATE commitments SET status=? WHERE id=?", (status, str(commitment_id))
            )

    def complete_commitments_near(
        self,
        kind: str,
        x: float,
        y: float,
        z: float,
        *,
        dimension: str = "overworld",
        radius: float = 6.0,
    ) -> int:
        rows = self._conn.execute(
            "SELECT * FROM commitments WHERE kind=? AND status IN ('pending', 'triggered') AND dimension=?",
            (kind, dimension),
        ).fetchall()
        done_ids: list[str] = []
        for r in rows:
            if r["x"] is None or r["y"] is None or r["z"] is None:
                continue
            if _dist3(x, y, z, float(r["x"]), float(r["y"]), float(r["z"])) <= radius:
                done_ids.append(str(r["id"]))
        if done_ids:
            with self._conn:
                for cid in done_ids:
                    self._conn.execute("UPDATE commitments SET status='done' WHERE id=?", (cid,))
        return len(done_ids)

    # -- L3: dual-horizon goals (short_term & long_term) --------------------
    def upsert_goal(
        self,
        goal_id: str,
        horizon: str,
        title: str,
        *,
        detail: str = "",
        priority: int = 50,
        ttl_s: float | None = None,
        now: float | None = None,
    ) -> GoalRecord:
        if horizon not in ("short_term", "long_term"):
            raise ValueError(f"invalid goal horizon: {horizon}")
        ts = self._clock() if now is None else float(now)
        if ttl_s is not None:
            exp: float | None = ts + max(30.0, float(ttl_s))
        elif horizon == "short_term":
            exp = ts + DEFAULT_SHORT_GOAL_TTL_S
        else:
            exp = None
        clean_title = title.strip()[:80]
        clean_detail = detail.strip()[:160]
        prio = max(0, min(100, int(priority)))
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO goals (id, horizon, title, detail, status, priority, created_at, updated_at, expires_at)
                VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    horizon=excluded.horizon,
                    title=excluded.title,
                    detail=excluded.detail,
                    status='active',
                    priority=excluded.priority,
                    updated_at=excluded.updated_at,
                    expires_at=excluded.expires_at
                """,
                (str(goal_id), horizon, clean_title, clean_detail, prio, ts, ts, exp),
            )
            if horizon == "short_term":
                # Keep short-term working goals focused (at most MAX_ACTIVE_SHORT_GOALS)
                # so stale/duplicate goals never pile up and mislead planning.
                overflow = self._conn.execute(
                    """
                    SELECT id FROM goals
                    WHERE status='active' AND horizon='short_term'
                    ORDER BY updated_at DESC, priority DESC
                    LIMIT -1 OFFSET ?
                    """,
                    (MAX_ACTIVE_SHORT_GOALS,),
                ).fetchall()
                for row in overflow:
                    self._conn.execute(
                        "UPDATE goals SET status='completed', updated_at=? WHERE id=?",
                        (ts, str(row["id"])),
                    )
        return GoalRecord(
            id=str(goal_id),
            horizon=horizon,
            title=clean_title,
            detail=clean_detail,
            status="active",
            priority=prio,
            created_at=ts,
            updated_at=ts,
            expires_at=exp,
        )

    def list_active_goals(
        self, *, horizon: str | None = None, now: float | None = None, limit: int = 6
    ) -> list[GoalRecord]:
        ts = self._clock() if now is None else float(now)
        with self._conn:
            self._conn.execute(
                "UPDATE goals SET status='completed' WHERE status='active' AND expires_at IS NOT NULL AND expires_at < ?",
                (ts,),
            )
        if horizon:
            rows = self._conn.execute(
                "SELECT * FROM goals WHERE status='active' AND horizon=? ORDER BY priority DESC, updated_at DESC LIMIT ?",
                (horizon, int(limit)),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM goals WHERE status='active' ORDER BY priority DESC, updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            GoalRecord(
                id=str(r["id"]),
                horizon=str(r["horizon"]),
                title=str(r["title"]),
                detail=str(r["detail"]),
                status=str(r["status"]),
                priority=int(r["priority"]),
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"]),
                expires_at=float(r["expires_at"]) if r["expires_at"] is not None else None,
            )
            for r in rows
        ]

    def update_goal_status(self, goal_id: str, status: str, *, now: float | None = None) -> None:
        if status not in ("active", "completed", "paused", "dropped"):
            raise ValueError(f"invalid goal status: {status}")
        ts = self._clock() if now is None else float(now)
        with self._conn:
            self._conn.execute(
                "UPDATE goals SET status=?, updated_at=? WHERE id=?", (status, ts, str(goal_id))
            )

    def drop_latest_goal(self, *, horizon: str | None = None, now: float | None = None) -> GoalRecord | None:
        goals = self.list_active_goals(horizon=horizon, now=now, limit=1)
        if not goals:
            return None
        self.update_goal_status(goals[0].id, "dropped", now=now)
        return goals[0]

    def complete_matching_goals(
        self,
        keywords: Sequence[str],
        *,
        horizon: str | None = "short_term",
        now: float | None = None,
    ) -> int:
        """Auto-complete active goals whose title/id matches any given keyword."""
        needles = [k.strip().lower() for k in keywords if isinstance(k, str) and k.strip()]
        if not needles:
            return 0
        ts = self._clock() if now is None else float(now)
        active = self.list_active_goals(horizon=horizon, now=ts, limit=12)
        matched = [
            g.id
            for g in active
            if any(n in g.title.lower() or n in g.id.lower() for n in needles)
        ]
        if matched:
            with self._conn:
                for gid in matched:
                    self._conn.execute(
                        "UPDATE goals SET status='completed', updated_at=? WHERE id=?",
                        (ts, gid),
                    )
        return len(matched)

    # -- L4: selective episodic & preference memory -------------------------
    def remember(
        self,
        category: str,
        key: str,
        summary: str,
        *,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        dimension: str | None = None,
        salience: float = 0.6,
        ttl_s: float | None = None,
        now: float | None = None,
    ) -> EpisodicMemoryRecord:
        if category not in ("preference", "standing_order", "observation", "event"):
            raise ValueError(f"invalid episodic memory category: {category}")
        ts = self._clock() if now is None else float(now)
        clean_key = key.strip().lower()[:64]
        clean_summary = summary.strip()[:60]
        sal = max(0.1, min(1.0, float(salience)))
        if ttl_s is not None:
            exp: float | None = ts + max(60.0, float(ttl_s))
        elif category == "event":
            exp = ts + DEFAULT_EVENT_TTL_S
        else:
            exp = None
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO episodic_memories (
                    category, key, summary, x, y, z, dimension,
                    salience, hit_count, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    category=excluded.category,
                    summary=excluded.summary,
                    x=COALESCE(excluded.x, episodic_memories.x),
                    y=COALESCE(excluded.y, episodic_memories.y),
                    z=COALESCE(excluded.z, episodic_memories.z),
                    dimension=COALESCE(excluded.dimension, episodic_memories.dimension),
                    salience=MIN(1.0, MAX(episodic_memories.salience, excluded.salience) + 0.05),
                    hit_count=episodic_memories.hit_count + 1,
                    updated_at=excluded.updated_at,
                    expires_at=excluded.expires_at
                """,
                (
                    category,
                    clean_key,
                    clean_summary,
                    float(x) if x is not None else None,
                    float(y) if y is not None else None,
                    float(z) if z is not None else None,
                    dimension,
                    sal,
                    ts,
                    ts,
                    exp,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM episodic_memories WHERE key=?", (clean_key,)
            ).fetchone()
        return self._row_to_episodic(row)

    def _row_to_episodic(self, row: sqlite3.Row) -> EpisodicMemoryRecord:
        return EpisodicMemoryRecord(
            id=int(row["id"]),
            category=str(row["category"]),
            key=str(row["key"]),
            summary=str(row["summary"]),
            x=float(row["x"]) if row["x"] is not None else None,
            y=float(row["y"]) if row["y"] is not None else None,
            z=float(row["z"]) if row["z"] is not None else None,
            dimension=str(row["dimension"]) if row["dimension"] is not None else None,
            salience=float(row["salience"]),
            hit_count=int(row["hit_count"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            expires_at=float(row["expires_at"]) if row["expires_at"] is not None else None,
        )

    def list_memories(
        self,
        *,
        category: str | None = None,
        limit: int = 8,
        now: float | None = None,
    ) -> list[EpisodicMemoryRecord]:
        ts = self._clock() if now is None else float(now)
        with self._conn:
            self._conn.execute(
                "DELETE FROM episodic_memories WHERE expires_at IS NOT NULL AND expires_at < ?",
                (ts,),
            )
        if category:
            rows = self._conn.execute(
                """
                SELECT * FROM episodic_memories
                WHERE category=?
                ORDER BY salience DESC, hit_count DESC, updated_at DESC
                LIMIT ?
                """,
                (category, int(limit)),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM episodic_memories
                ORDER BY salience DESC, hit_count DESC, updated_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [self._row_to_episodic(r) for r in rows]

    def forget_memory(self, key_or_substring: str) -> int:
        needle = (key_or_substring or "").strip()
        if not needle:
            return 0
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM episodic_memories WHERE key=? OR summary LIKE ?",
                (needle.lower(), f"%{needle}%"),
            )
            return int(cur.rowcount or 0)

    # -- Prompt Rendering (budget-bounded, relevance-aware) -----------------
    def render_context(
        self,
        *,
        observation: Mapping[str, Any] | None = None,
        query_text: str = "",
        now: float | None = None,
        max_chars: int = DEFAULT_PROMPT_MAX_CHARS,
        max_chests: int = 3,
    ) -> str:
        """Render a compact, priority-packed Chinese memory summary within ``max_chars``."""
        ts = self._clock() if now is None else float(now)
        bot_pos, bot_dim = _bot_pos_and_dim(observation)
        q = (query_text or "").strip().lower()

        sections: list[tuple[int, str]] = []

        # 1. Home anchor (always included first)
        home = self.get_home()
        if home is not None:
            dist_note = ""
            if bot_pos is not None and home["dimension"] == bot_dim:
                d = _dist3(bot_pos[0], bot_pos[1], bot_pos[2], home["x"], home["y"], home["z"])
                dist_note = f"(距{d:.0f}格)"
            sections.append(
                (100, f"家({home['label']}) @ ({home['x']:.0f}, {home['y']:.0f}, {home['z']:.0f}){dist_note}")
            )
        else:
            sections.append(
                (100, "家坐标：暂未记录（还不知道家在哪，不能带路回家；可点床设复活点或说「记住这里是我家」来记录）")
            )

        # 2. Active death record (high priority while drops may still exist)
        death = self.get_active_death(now=ts)
        if death is not None:
            rem = death.remaining_s(ts)
            rem_text = f"剩约{int(rem)}秒" if rem > 0 else "已超5分钟(可能已消失)"
            top_items = "、".join(f"{i['name']}x{i['count']}" for i in death.items[:4])
            item_note = f"，掉落:{top_items}" if top_items else ""
            sections.append(
                (95, f"上次死亡点 @ ({death.x:.0f}, {death.y:.0f}, {death.z:.0f})[{rem_text}{item_note}]")
            )

        # 3. Pending short-term commitments (e.g. furnace smelting)
        commitments = self.list_pending_commitments(now=ts, limit=3)
        if commitments:
            parts: list[str] = []
            for cm in commitments:
                rem = cm.remaining_s(ts)
                timing = "已可收取" if rem <= 0 else f"约{int(rem)}s后可收"
                loc = f"@({cm.x:.0f},{cm.y:.0f},{cm.z:.0f})" if cm.x is not None and cm.y is not None and cm.z is not None else ""
                parts.append(f"{cm.summary}{loc}({timing})")
            sections.append((90, "短期记忆/待办：" + "；".join(parts)))

        # 4. Active goals (short-term & long-term)
        short_goals = self.list_active_goals(horizon="short_term", now=ts, limit=2)
        long_goals = self.list_active_goals(horizon="long_term", now=ts, limit=2)
        if short_goals:
            sections.append((82, "短期目标：" + "；".join(g.title for g in short_goals)))
        if long_goals:
            sections.append((80, "长期目标：" + "；".join(g.title for g in long_goals)))

        # 5. Standing orders & player preferences
        orders = self.list_memories(category="standing_order", limit=3, now=ts)
        prefs = self.list_memories(category="preference", limit=3, now=ts)
        pref_items = [m.summary for m in orders] + [m.summary for m in prefs]
        if pref_items:
            sections.append((75, "玩家偏好/长期指令：" + "；".join(pref_items[:4])))

        # 6. Chests (sorted by proximity if bot position known, otherwise newest)
        chests = self.list_chests(dimension=bot_dim if bot_pos is not None else None)
        if not chests:
            chests = self.list_chests()
        if bot_pos is not None and chests:
            chests = sorted(
                chests,
                key=lambda c: _dist3(bot_pos[0], bot_pos[1], bot_pos[2], c.x, c.y, c.z),
            )
        chest_boost = 78 if any(w in q for w in ("箱", "储", "料", "煤", "铁", "鐵", "木", "食", "燃料", "烧", "烤", "做", "合", "缺", "chest", "iron")) else 68
        _JUNK_CHEST_ITEMS = frozenset(
            {
                "granite",
                "diorite",
                "andesite",
                "gravel",
                "dirt",
                "wheat_seeds",
                "rotten_flesh",
                "brown_egg",
                "white_banner",
            }
        )
        _QUERY_ALIASES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
            (("铁", "鐵", "iron"), ("iron",)),
            (("金", "gold"), ("gold",)),
            (("钻", "鑽", "diamond"), ("diamond",)),
            (("铜", "銅", "copper"), ("copper",)),
            (("煤", "炭", "coal"), ("coal", "charcoal")),
            (("木", "树", "樹", "板", "wood", "log", "plank"), ("log", "plank", "stick")),
            (("食", "吃", "肉", "面包", "food", "bread"), ("beef", "pork", "chicken", "mutton", "bread", "apple", "cod", "salmon", "carrot", "potato")),
            (("书", "書", "纸", "紙", "皮", "book", "paper", "leather"), ("book", "paper", "leather", "sugar_cane")),
            (("红石", "紅石", "redstone"), ("redstone",)),
            (("斧", "镐", "鎬", "剑", "劍", "甲", "盾", "tool", "armor"), ("pickaxe", "axe", "sword", "helmet", "chestplate", "leggings", "boots", "shield")),
        )
        query_needles: list[str] = []
        for triggers, targets in _QUERY_ALIASES:
            if any(t in q for t in triggers):
                query_needles.extend(targets)

        def _chest_item_rank(entry: Mapping[str, Any]) -> tuple[int, int, str]:
            nm = str(entry.get("name") or "").lower()
            cnt = int(entry.get("count") or 0)
            if query_needles and any(needle in nm for needle in query_needles):
                return (0, -cnt, nm)
            if any(
                key in nm
                for key in (
                    "diamond",
                    "iron_ingot",
                    "raw_iron",
                    "gold_ingot",
                    "netherite",
                    "emerald",
                    "_helmet",
                    "_chestplate",
                    "_leggings",
                    "_boots",
                    "_sword",
                    "_pickaxe",
                    "_axe",
                    "shield",
                    "cooked_",
                    "bread",
                    "coal",
                    "charcoal",
                    "_log",
                    "_planks",
                    "book",
                    "leather",
                    "redstone",
                    "obsidian",
                )
            ):
                return (1, -cnt, nm)
            if nm in _JUNK_CHEST_ITEMS:
                return (3, -cnt, nm)
            return (2, -cnt, nm)

        for idx, chest in enumerate(chests[:max_chests]):
            ranked_items = sorted(chest.items, key=_chest_item_rank)
            shown = ranked_items[:10]
            top = ", ".join(f"{i['name']}x{i['count']}" for i in shown) or "空"
            if len(ranked_items) > len(shown):
                top += f" 等共{len(ranked_items)}种"
            age_text = _age_label_zh(max(0.0, ts - chest.updated_at))
            certainty = "已确认" if chest.is_fresh(ts) else "较旧需确认"
            dist_tag = ""
            if bot_pos is not None and chest.dimension == bot_dim:
                d = _dist3(bot_pos[0], bot_pos[1], bot_pos[2], chest.x, chest.y, chest.z)
                dist_tag = f"/距{d:.0f}格"
            sections.append(
                (chest_boost - idx, f"箱子({chest.x},{chest.y},{chest.z})[{age_text}/{certainty}{dist_tag}]: {top}")
            )

        # 7. Notable world observations & recent events
        evt_mems = self.list_memories(category="event", limit=2, now=ts)
        obs_mems = self.list_memories(category="observation", limit=3, now=ts)
        host_death_mem = next((m for m in evt_mems if m.key == "host_last_death"), None)
        if host_death_mem is not None and host_death_mem.x is not None and host_death_mem.y is not None and host_death_mem.z is not None:
            age_s = max(0.0, ts - host_death_mem.updated_at)
            death_query = any(w in q for w in ("死", "挂", "掉", "在哪", "捡", "death"))
            hd_prio = 96 if (death_query or age_s <= 360.0) else 72
            rem_s = max(0, int(300.0 - age_s))
            rem_tag = f"剩约{rem_s}秒" if rem_s > 0 else _age_label_zh(age_s)
            sections.append(
                (
                    hd_prio,
                    f"玩家上次死亡点 @ ({host_death_mem.x:.0f}, {host_death_mem.y:.0f}, {host_death_mem.z:.0f})[{rem_tag}]",
                )
            )
        selected_obs: list[str] = []
        for m in [m for m in evt_mems if m.key != "host_last_death"] + obs_mems:
            if m.x is not None and m.y is not None and m.z is not None:
                selected_obs.append(f"{m.summary}({m.x:.0f},{m.y:.0f},{m.z:.0f})")
            else:
                selected_obs.append(m.summary)
        if selected_obs:
            sections.append((60, "环境观测/事件：" + "；".join(selected_obs[:3])))

        # 8. POIs
        pois = self.list_pois(limit=4)
        if pois:
            poi_str = "、".join(f"{p.label}({p.x:.0f},{p.y:.0f},{p.z:.0f})" for p in pois)
            sections.append((55, f"已知地点：{poi_str}"))

        # Budget-bounded packing (preserve high-priority sections first, keep natural reading order)
        budget = max(80, int(max_chars))
        picked_indices: set[int] = set()
        used = 0
        for idx, (_prio, text) in sorted(enumerate(sections), key=lambda pair: (-pair[1][0], pair[0])):
            extra = len(text) + (1 if picked_indices else 0)
            if used + extra <= budget:
                picked_indices.add(idx)
                used += extra
            elif not picked_indices:
                picked_indices.add(idx)
                used = len(text)

        ordered = [sections[i][1] for i in sorted(picked_indices)]
        joined = "\n".join(ordered)
        if len(joined) > budget:
            return joined[: max(0, budget - 1)] + "…"
        return joined

    def summarize_for_prompt(self, *, now: float | None = None, max_chests: int = 3) -> str:
        """Backward-compatible prompt summary (delegates to ``render_context`` with generous budget)."""
        return self.render_context(now=now, max_chars=420, max_chests=max_chests)
