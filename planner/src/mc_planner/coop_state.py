"""Shared Co-op Blackboard (Stage 2).

Maintains live partnership state between the host player and the companion bot:
  - current shared goal & division of labor (hostRole / botRole);
  - pending proposal waiting for a quick 0ms host confirmation ("行/算了");
  - bounded 10-turn dialogue memory;
  - autonomy / chattiness level ("obedient" | "partner" | "lively") with
    anti-annoyance cooldowns and per-topic deduplication.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

AutonomyLevel = Literal["obedient", "partner", "lively"]

MAX_DIALOGUE_TURNS = 10
DEFAULT_PROPOSAL_TTL_S = 45.0
DEFAULT_SHARED_GOAL_TTL_S = 180.0
DEFAULT_THINK_COOLDOWN_S = 28.0
DEFAULT_SYSTEM1_COOLDOWN_S = 4.0
DEFAULT_SPEAK_COOLDOWN_S = 40.0
DEFAULT_URGENT_SPEAK_COOLDOWN_S = 25.0
DEFAULT_TOPIC_COOLDOWN_S = 180.0
DEFAULT_QUIET_DURATION_S = 600.0

_PUNCT = re.compile(r"[。！？!?.,，、~\s]+$")

_ACCEPT_WORDS = frozenset(
    {
        "行",
        "行啊",
        "行吧",
        "好",
        "好啊",
        "好的",
        "好呀",
        "好嘞",
        "可以",
        "可以啊",
        "没问题",
        "走",
        "走吧",
        "走起",
        "去吧",
        "你去吧",
        "去看看",
        "去看吧",
        "你拿吧",
        "拿吧",
        "去拿吧",
        "拿点吧",
        "翻翻吧",
        "干吧",
        "来吧",
        "嗯",
        "嗯嗯",
        "ok",
        "okay",
        "yes",
        "yep",
        "yeah",
        "sure",
        "alright",
        "go",
        "go ahead",
        "do it",
        "sounds good",
        "lets go",
        "let's go",
    }
)

_REJECT_WORDS = frozenset(
    {
        "算了",
        "算了吧",
        "不用",
        "不用了",
        "先不用",
        "先不用了",
        "不需要",
        "别",
        "别去",
        "先别",
        "先别去",
        "不要",
        "不了",
        "不用管",
        "我自己来",
        "no",
        "nope",
        "nah",
        "cancel",
        "nevermind",
        "never mind",
        "no thanks",
        "skip",
    }
)

_QUIET_PATTERNS = (
    "安静点",
    "安静一下",
    "先别说话",
    "别说话",
    "少说点",
    "少说话",
    "闭嘴",
    "别吵",
    "先安静",
    "听令模式",
    "be quiet",
    "quiet mode",
    "silent mode",
    "shush",
)

_LIVELY_PATTERNS = (
    "活泼点",
    "可以说话了",
    "聊聊天",
    "恢复活泼",
    "搭子模式",
    "朋友模式",
    "正常说话",
    "lively mode",
    "chatty mode",
    "partner mode",
    "talk again",
)


def _norm_short(text: str) -> str:
    return _PUNCT.sub("", (text or "").strip().lower())


def classify_proposal_reply(text: str) -> Literal["accept", "reject"] | None:
    """Zero-latency deterministic classifier for confirming/rejecting a proposal."""
    cleaned = _norm_short(text)
    if not cleaned or len(cleaned) > 16:
        return None
    if cleaned in _ACCEPT_WORDS:
        return "accept"
    if cleaned in _REJECT_WORDS:
        return "reject"
    return None


def classify_autonomy_toggle(text: str) -> AutonomyLevel | None:
    """Detects explicit host requests to turn down or restore chattiness."""
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return None
    if any(pat in cleaned for pat in _QUIET_PATTERNS):
        return "obedient"
    if any(pat in cleaned for pat in _LIVELY_PATTERNS):
        return "lively"
    return None


@dataclass
class Proposal:
    proposal_id: str
    summary: str
    created_at: float
    expires_at: float
    skill_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    shared_goal: str | None = None
    host_role: str | None = None
    bot_role: str | None = None
    topic: str = "general"
    status: Literal["pending", "accepted", "rejected", "expired"] = "pending"

    def is_active(self, now: float) -> bool:
        return self.status == "pending" and now < self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposalId": self.proposal_id,
            "summary": self.summary,
            "createdAt": self.created_at,
            "expiresAt": self.expires_at,
            "skillId": self.skill_id,
            "params": dict(self.params),
            "sharedGoal": self.shared_goal,
            "hostRole": self.host_role,
            "botRole": self.bot_role,
            "topic": self.topic,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Proposal | None":
        if not isinstance(raw, Mapping):
            return None
        pid = raw.get("proposalId")
        summary = raw.get("summary")
        if not isinstance(pid, str) or not isinstance(summary, str):
            return None
        return cls(
            proposal_id=pid,
            summary=summary,
            created_at=float(raw.get("createdAt") or 0.0),
            expires_at=float(raw.get("expiresAt") or 0.0),
            skill_id=raw.get("skillId") if isinstance(raw.get("skillId"), str) else None,
            params=dict(raw.get("params") or {}) if isinstance(raw.get("params"), Mapping) else {},
            shared_goal=raw.get("sharedGoal") if isinstance(raw.get("sharedGoal"), str) else None,
            host_role=raw.get("hostRole") if isinstance(raw.get("hostRole"), str) else None,
            bot_role=raw.get("botRole") if isinstance(raw.get("botRole"), str) else None,
            topic=str(raw.get("topic") or "general"),
            status=str(raw.get("status") or "pending"),  # type: ignore[arg-type]
        )


@dataclass
class DialogueTurn:
    speaker: Literal["host", "bot"]
    text: str
    ts: float

    def to_dict(self) -> dict[str, Any]:
        return {"speaker": self.speaker, "text": self.text, "ts": self.ts}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DialogueTurn | None":
        if not isinstance(raw, Mapping):
            return None
        speaker = raw.get("speaker")
        text = raw.get("text")
        if speaker not in ("host", "bot") or not isinstance(text, str):
            return None
        return cls(speaker=speaker, text=text, ts=float(raw.get("ts") or 0.0))


class CoopState:
    """Mutable in-memory shared blackboard with JSON export/restore."""

    def __init__(
        self,
        *,
        autonomy: AutonomyLevel = "lively",
        think_cooldown_s: float = DEFAULT_THINK_COOLDOWN_S,
        system1_cooldown_s: float = DEFAULT_SYSTEM1_COOLDOWN_S,
        speak_cooldown_s: float = DEFAULT_SPEAK_COOLDOWN_S,
        urgent_speak_cooldown_s: float = DEFAULT_URGENT_SPEAK_COOLDOWN_S,
        topic_cooldown_s: float = DEFAULT_TOPIC_COOLDOWN_S,
        clock=time.time,
    ) -> None:
        self._clock = clock
        self.autonomy: AutonomyLevel = autonomy
        self.think_cooldown_s = float(think_cooldown_s)
        self.system1_cooldown_s = float(system1_cooldown_s)
        self.speak_cooldown_s = float(speak_cooldown_s)
        self.urgent_speak_cooldown_s = float(urgent_speak_cooldown_s)
        self.topic_cooldown_s = float(topic_cooldown_s)

        self.shared_goal: str = ""
        self.host_role: str = ""
        self.bot_role: str = ""
        self.roles_updated_at: float = 0.0
        self.active_coop_activity: str = ""
        self.active_coop_at: float = 0.0
        self.quiet_until: float = 0.0
        self.pending_proposal: Proposal | None = None
        self.dialogue_history: list[DialogueTurn] = []
        self.last_proactive_thought_at: float = 0.0
        self.last_system1_eval_at: float = 0.0
        self.last_proactive_say_at: float = 0.0
        self.recent_topics: dict[str, float] = {}
        self.recent_completed_skills: dict[str, float] = {}
        self.recent_survival_needs: dict[str, float] = {}
        self.recent_proactive_lines: list[tuple[str, float]] = []
        self.signal_cursor: int = 0

    # -- dialogue memory ----------------------------------------------------
    def add_turn(self, speaker: Literal["host", "bot"], text: str, *, now: float | None = None) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        ts = self._clock() if now is None else float(now)
        clipped = cleaned[:200]
        if self.dialogue_history:
            last = self.dialogue_history[-1]
            if last.speaker == speaker and last.text == clipped and abs(ts - last.ts) <= 5.0:
                return
        self.dialogue_history.append(DialogueTurn(speaker=speaker, text=clipped, ts=ts))
        if len(self.dialogue_history) > MAX_DIALOGUE_TURNS:
            del self.dialogue_history[: len(self.dialogue_history) - MAX_DIALOGUE_TURNS]

    # -- shared roles & proposals -------------------------------------------
    def update_roles(
        self,
        *,
        shared_goal: str | None = None,
        host_role: str | None = None,
        bot_role: str | None = None,
        now: float | None = None,
    ) -> None:
        updated = False
        if isinstance(shared_goal, str) and shared_goal.strip():
            self.shared_goal = shared_goal.strip()[:120]
            updated = True
        if isinstance(host_role, str) and host_role.strip():
            self.host_role = host_role.strip()[:120]
            updated = True
        if isinstance(bot_role, str) and bot_role.strip():
            self.bot_role = bot_role.strip()[:120]
            updated = True
        if updated:
            self.roles_updated_at = self._clock() if now is None else float(now)

    def clear_stale_roles(self, *, ttl_s: float = DEFAULT_SHARED_GOAL_TTL_S, now: float | None = None) -> None:
        if not (self.shared_goal or self.host_role or self.bot_role):
            return
        if self.roles_updated_at <= 0.0:
            return
        ts = self._clock() if now is None else float(now)
        if ts - self.roles_updated_at > ttl_s:
            self.shared_goal = ""
            self.host_role = ""
            self.bot_role = ""
            self.roles_updated_at = 0.0

    def set_proposal(
        self,
        summary: str,
        *,
        skill_id: str | None = None,
        params: Mapping[str, Any] | None = None,
        shared_goal: str | None = None,
        host_role: str | None = None,
        bot_role: str | None = None,
        topic: str = "general",
        ttl_s: float = DEFAULT_PROPOSAL_TTL_S,
        now: float | None = None,
    ) -> Proposal:
        ts = self._clock() if now is None else float(now)
        proposal = Proposal(
            proposal_id=f"prop-{uuid.uuid4().hex[:8]}",
            summary=summary.strip()[:160],
            created_at=ts,
            expires_at=ts + max(10.0, float(ttl_s)),
            skill_id=skill_id,
            params=dict(params or {}),
            shared_goal=shared_goal,
            host_role=host_role,
            bot_role=bot_role,
            topic=topic or "general",
            status="pending",
        )
        self.pending_proposal = proposal
        return proposal

    def active_proposal(self, *, now: float | None = None) -> Proposal | None:
        ts = self._clock() if now is None else float(now)
        prop = self.pending_proposal
        if prop is None:
            return None
        if prop.status == "pending" and ts >= prop.expires_at:
            prop.status = "expired"
            return None
        return prop if prop.is_active(ts) else None

    def clear_pending_proposal(self) -> None:
        """Retire any pending proposal once conversation moves on to a new topic/command."""
        prop = self.pending_proposal
        if prop is not None and prop.status == "pending":
            prop.status = "expired"
        self.pending_proposal = None

    def resolve_proposal(
        self, decision: Literal["accept", "reject"], *, now: float | None = None
    ) -> Proposal | None:
        prop = self.active_proposal(now=now)
        if prop is None:
            return None
        if decision == "accept":
            prop.status = "accepted"
            self.update_roles(
                shared_goal=prop.shared_goal,
                host_role=prop.host_role,
                bot_role=prop.bot_role,
                now=now,
            )
        else:
            prop.status = "rejected"
            self.mark_topic(prop.topic, now=now)
        return prop

    # -- autonomy & anti-annoyance guardrails -------------------------------
    def set_autonomy(self, level: AutonomyLevel, *, quiet_duration_s: float = DEFAULT_QUIET_DURATION_S, now: float | None = None) -> None:
        ts = self._clock() if now is None else float(now)
        self.autonomy = level
        if level == "obedient":
            self.quiet_until = ts + quiet_duration_s
        else:
            self.quiet_until = 0.0

    def is_quiet(self, *, now: float | None = None) -> bool:
        ts = self._clock() if now is None else float(now)
        return self.autonomy == "obedient" or ts < self.quiet_until

    def can_think_proactively(self, *, urgent: bool = False, now: float | None = None) -> bool:
        ts = self._clock() if now is None else float(now)
        if self.autonomy == "obedient" and not urgent:
            return False
        if urgent:
            return ts - self.last_proactive_thought_at >= 5.0
        return ts - self.last_proactive_thought_at >= self.think_cooldown_s

    def note_proactive_thought(self, *, now: float | None = None) -> None:
        self.last_proactive_thought_at = self._clock() if now is None else float(now)

    def can_run_system1(self, *, urgent: bool = False, now: float | None = None) -> bool:
        ts = self._clock() if now is None else float(now)
        if self.autonomy == "obedient" and not urgent:
            return False
        min_gap = 2.0 if urgent else self.system1_cooldown_s
        return ts - self.last_system1_eval_at >= min_gap

    def note_system1_eval(self, *, now: float | None = None) -> None:
        self.last_system1_eval_at = self._clock() if now is None else float(now)

    def note_active_coop(self, activity: str, *, now: float | None = None) -> None:
        cleaned = (activity or "").strip()[:100]
        if not cleaned:
            return
        self.active_coop_activity = cleaned
        self.active_coop_at = self._clock() if now is None else float(now)

    def current_active_coop(self, *, ttl_s: float = 60.0, now: float | None = None) -> str:
        if not self.active_coop_activity:
            return ""
        ts = self._clock() if now is None else float(now)
        if self.active_coop_at > 0.0 and ts - self.active_coop_at > ttl_s:
            return ""
        return self.active_coop_activity

    def can_speak_proactively(
        self, *, topic: str = "general", urgent: bool = False, now: float | None = None
    ) -> bool:
        ts = self._clock() if now is None else float(now)
        if self.is_quiet(now=ts) and not urgent:
            return False
        min_gap = self.urgent_speak_cooldown_s if urgent else self.speak_cooldown_s
        if self.last_proactive_say_at > 0.0 and ts - self.last_proactive_say_at < min_gap:
            return False
        if topic and (not urgent or topic == "dusk"):
            last_topic = self.recent_topics.get(topic, 0.0)
            if last_topic > 0.0 and ts - last_topic < self.topic_cooldown_s:
                return False
        return True

    def mark_proactive_spoke(self, *, topic: str = "general", now: float | None = None) -> None:
        ts = self._clock() if now is None else float(now)
        self.last_proactive_say_at = ts
        if topic:
            self.mark_topic(topic, now=ts)

    def mark_topic(self, topic: str, *, now: float | None = None) -> None:
        ts = self._clock() if now is None else float(now)
        if not topic:
            return
        self.recent_topics[topic] = ts
        # Keep map bounded
        if len(self.recent_topics) > 32:
            oldest = sorted(self.recent_topics.items(), key=lambda kv: kv[1])[:8]
            for key, _ in oldest:
                self.recent_topics.pop(key, None)

    def note_skill_completed(self, skill_id: str, *, now: float | None = None) -> None:
        if not skill_id:
            return
        ts = self._clock() if now is None else float(now)
        self.recent_completed_skills[skill_id] = ts

    def was_skill_recently_completed(
        self, skill_id: str, *, within_s: float = 15.0, now: float | None = None
    ) -> bool:
        if not skill_id:
            return False
        ts = self._clock() if now is None else float(now)
        last = self.recent_completed_skills.get(skill_id)
        return last is not None and (ts - last) <= within_s

    def note_survival_need_attempt(self, key: str, *, now: float | None = None) -> None:
        if not key:
            return
        ts = self._clock() if now is None else float(now)
        self.recent_survival_needs[key] = ts

    def can_attempt_survival_need(
        self, key: str, *, cooldown_s: float = 60.0, now: float | None = None
    ) -> bool:
        if not key:
            return False
        ts = self._clock() if now is None else float(now)
        last = self.recent_survival_needs.get(key)
        return last is None or (ts - last) >= cooldown_s

    def is_duplicate_proactive_line(
        self, text: str, *, within_s: float = 360.0, now: float | None = None
    ) -> bool:
        norm = _norm_short(text)
        if not norm:
            return False
        ts = self._clock() if now is None else float(now)
        self.recent_proactive_lines = [
            (line, t) for line, t in self.recent_proactive_lines if ts - t <= within_s
        ][-10:]
        return any(line == norm for line, _ in self.recent_proactive_lines)

    def note_proactive_line(self, text: str, *, now: float | None = None) -> None:
        norm = _norm_short(text)
        if not norm:
            return
        ts = self._clock() if now is None else float(now)
        self.recent_proactive_lines.append((norm, ts))
        if len(self.recent_proactive_lines) > 10:
            self.recent_proactive_lines = self.recent_proactive_lines[-10:]

    def reset_for_session(self) -> None:
        self.pending_proposal = None
        self.signal_cursor = 0

    # -- prompt formatting & persistence ------------------------------------
    def format_context_zh(self, *, now: float | None = None) -> str:
        ts = self._clock() if now is None else float(now)
        self.clear_stale_roles(now=ts)
        lines: list[str] = []
        mode_zh = {"obedient": "安静听令", "partner": "稳重搭子", "lively": "活泼朋友"}.get(
            self.autonomy, self.autonomy
        )
        lines.append(f"协作模式：{mode_zh}")
        if self.shared_goal:
            lines.append(f"共同目标：{self.shared_goal}")
        if self.host_role or self.bot_role:
            lines.append(
                f"当前分工：玩家={self.host_role or '自由行动'}；我={self.bot_role or '机动配合'}"
            )
        active_coop = self.current_active_coop(now=ts)
        if active_coop:
            lines.append(f"进行中协作：{active_coop}")
        prop = self.active_proposal(now=ts)
        if prop is not None:
            lines.append(f"待确认提议：{prop.summary}")
        if self.dialogue_history:
            recent = self.dialogue_history[-6:]
            convo = " / ".join(
                f"{'玩家' if t.speaker == 'host' else '我'}:{t.text}" for t in recent
            )
            lines.append(f"最近对话：{convo}")
        return "\n".join(lines)

    def export_state(self) -> dict[str, Any]:
        return {
            "autonomy": self.autonomy,
            "sharedGoal": self.shared_goal,
            "hostRole": self.host_role,
            "botRole": self.bot_role,
            "rolesUpdatedAt": self.roles_updated_at,
            "quietUntil": self.quiet_until,
            "pendingProposal": self.pending_proposal.to_dict() if self.pending_proposal else None,
            "dialogueHistory": [t.to_dict() for t in self.dialogue_history[-MAX_DIALOGUE_TURNS:]],
            "lastProactiveThoughtAt": self.last_proactive_thought_at,
            "lastProactiveSayAt": self.last_proactive_say_at,
            "recentTopics": dict(self.recent_topics),
            "signalCursor": self.signal_cursor,
        }

    def restore_state(self, raw: Mapping[str, Any] | None) -> None:
        if not isinstance(raw, Mapping):
            return
        autonomy = raw.get("autonomy")
        if autonomy in ("obedient", "partner", "lively"):
            self.autonomy = autonomy  # type: ignore[assignment]
        if isinstance(raw.get("sharedGoal"), str):
            self.shared_goal = raw["sharedGoal"]
        if isinstance(raw.get("hostRole"), str):
            self.host_role = raw["hostRole"]
        if isinstance(raw.get("botRole"), str):
            self.bot_role = raw["botRole"]
        if isinstance(raw.get("rolesUpdatedAt"), (int, float)):
            self.roles_updated_at = float(raw["rolesUpdatedAt"])
        if isinstance(raw.get("quietUntil"), (int, float)):
            self.quiet_until = float(raw["quietUntil"])
        prop_raw = raw.get("pendingProposal")
        self.pending_proposal = Proposal.from_dict(prop_raw) if isinstance(prop_raw, Mapping) else None
        history_raw = raw.get("dialogueHistory")
        if isinstance(history_raw, list):
            parsed = [DialogueTurn.from_dict(item) for item in history_raw]
            self.dialogue_history = [t for t in parsed if t is not None][-MAX_DIALOGUE_TURNS:]
        if isinstance(raw.get("lastProactiveThoughtAt"), (int, float)):
            self.last_proactive_thought_at = float(raw["lastProactiveThoughtAt"])
        if isinstance(raw.get("lastProactiveSayAt"), (int, float)):
            self.last_proactive_say_at = float(raw["lastProactiveSayAt"])
        topics = raw.get("recentTopics")
        if isinstance(topics, Mapping):
            self.recent_topics = {
                str(k): float(v)
                for k, v in topics.items()
                if isinstance(k, str) and isinstance(v, (int, float))
            }
        if isinstance(raw.get("signalCursor"), int) and raw["signalCursor"] >= 0:
            self.signal_cursor = int(raw["signalCursor"])
