"""SQLite World Memory & Freshness-Aware Resource Ledger (Stage 2).

Stores cross-session survival knowledge in ``planner/runs/world.db`` (or
``:memory:`` in tests):
  - ``home``: base / shelter coordinates
  - ``chests``: container coordinates + last observed item snapshot + timestamp
  - ``pois``: crafting tables, furnaces, beds, caves, villages, etc.
  - ``preferences``: persistent host preferences (autonomy, style, follow dist)

Freshness contract (zero fabrication):
  Every chest query carries ``fresh: bool`` and ``age_s``. Snapshots older than
  ``FRESH_TTL_S`` (5 min) are explicitly rendered as approximate ("大概有，需确认").
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

FRESH_TTL_S = 300.0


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


def _pos_key(x: int, y: int, z: int, dimension: str) -> str:
    return f"{dimension}:{x},{y},{z}"


def _age_label_zh(age_s: float) -> str:
    if age_s < 60:
        return "刚刚"
    mins = max(1, int(round(age_s / 60.0)))
    return f"约{mins}分钟前"


class WorldMemory:
    """Thread-safe lightweight SQLite store for companion world knowledge."""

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
                """
            )

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    # -- home ---------------------------------------------------------------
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

    # -- chests -------------------------------------------------------------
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

    # -- POIs & preferences -------------------------------------------------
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

    def summarize_for_prompt(self, *, now: float | None = None, max_chests: int = 3) -> str:
        ts = self._clock() if now is None else float(now)
        lines: list[str] = []
        home = self.get_home()
        if home is not None:
            lines.append(
                f"家({home['label']}) @ ({home['x']:.0f}, {home['y']:.0f}, {home['z']:.0f})"
            )
        chests = self.list_chests()[:max_chests]
        for chest in chests:
            top = ", ".join(f"{i['name']}x{i['count']}" for i in chest.items[:5]) or "空"
            age_text = _age_label_zh(max(0.0, ts - chest.updated_at))
            certainty = "已确认" if chest.is_fresh(ts) else "较旧需确认"
            lines.append(f"箱子({chest.x},{chest.y},{chest.z})[{age_text}/{certainty}]: {top}")
        pois = self.list_pois(limit=4)
        if pois:
            poi_str = "、".join(f"{p.label}({p.x:.0f},{p.y:.0f},{p.z:.0f})" for p in pois)
            lines.append(f"已知地点：{poi_str}")
        return "\n".join(lines)
