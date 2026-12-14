"""Push-to-Talk local voice input + natural Bot reply TTS daemon for mc-companion.

Captures 16 kHz mono audio while a global hotkey (default: Right Option / alt_r)
is held, transcribes locally on Apple Silicon via ``mlx-whisper`` with a
Minecraft domain vocabulary prompt, injects the transcript into the Executor's
``POST /voice`` endpoint (and displays it cleanly in Minecraft's chat box via
RCON ``tellraw`` or Executor chat echo), and speaks outgoing bot replies polled
from ``GET /bot-replies`` via natural neural TTS (``edge-tts`` with automatic
macOS ``say`` fallback and instant barge-in when PTT is pressed).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Protocol

import httpx

SAMPLE_RATE = 16_000
DEFAULT_MLX_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_FASTER_WHISPER_CPU_MODEL = "small"
DEFAULT_FASTER_WHISPER_CUDA_MODEL = "large-v3-turbo"
DEFAULT_MODEL = DEFAULT_MLX_MODEL
DEFAULT_BASE_URL = "http://127.0.0.1:8766"
DEFAULT_HOTKEY = "alt_r"
DEFAULT_MIN_DURATION_S = 0.25
DEFAULT_MIN_RMS = 0.004
DEFAULT_TTS_RATE = 205  # macOS say words/min
DEFAULT_SAPI_RATE = 2  # Windows SAPI5 rate (-10..10; 2 is slightly brisk)
DEFAULT_EDGE_RATE = "+12%"
DEFAULT_EDGE_VOICE_ZH = "zh-CN-XiaoxiaoNeural"
DEFAULT_EDGE_VOICE_EN = "en-US-AriaNeural"
DEFAULT_SAY_VOICE_ZH = "Tingting"
DEFAULT_SAY_VOICE_EN = "Samantha"


def default_asr_engine(
    *, sys_platform: str | None = None, machine: str | None = None
) -> str:
    """Pick optimal local ASR backend for the current OS/architecture."""
    plat = (sys_platform or sys.platform).lower()
    arch = (machine or platform.machine()).lower()
    if plat == "darwin" and arch in ("arm64", "aarch64"):
        return "mlx"
    return "faster-whisper"


def default_tts_engine(*, sys_platform: str | None = None) -> str:
    """Pick zero-latency local TTS backend for the current OS."""
    plat = (sys_platform or sys.platform).lower()
    if plat == "darwin":
        return "say"
    if plat == "win32":
        return "sapi"
    return "edge"


def _has_cuda_device() -> bool:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:
        pass
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def default_asr_model(asr_engine: str) -> str:
    if asr_engine == "mlx":
        return DEFAULT_MLX_MODEL
    return DEFAULT_FASTER_WHISPER_CUDA_MODEL if _has_cuda_device() else DEFAULT_FASTER_WHISPER_CPU_MODEL


DEFAULT_TTS_ENGINE = default_tts_engine()

# Pure domain nouns/phrases without meta-labels (avoids Whisper echoing prompt headers).
MC_INITIAL_PROMPT = (
    "过来，跟我走，停下，起床，挖铁矿，挖煤矿，挖钻石，砍树，原木，木板，圆石，"
    "做铁镐，做铁剑，做盾牌，做一套铁装备，铁头盔，铁胸甲，铁护腿，铁靴子，铁锭，"
    "熔炉，炉子，箱子，工作台，火把，黑曜石，附魔台，烤肉，面包，回家，睡觉，"
    "僵尸，骷髅，苦力怕，末影人。"
    "come here, follow me, stop, wake up, mine iron ore, chop wood, craft iron armor, chest, furnace."
)

# Common Whisper hallucinations on near-silent clips.
_HALLUCINATION_PATTERNS = (
    re.compile(r"^[\s.,!?;:，。！？；：、\-~…]+$"),
    re.compile(r"字幕由.*提供", re.IGNORECASE),
    re.compile(r"请不吝点赞|订阅.*转发|打赏支持", re.IGNORECASE),
    re.compile(r"谢谢观看|感谢观看|感谢收看|谢谢收看", re.IGNORECASE),
    re.compile(r"^(thank you( for watching)?|thanks for watching|you|bye|mbc)[.!?\s]*$", re.IGNORECASE),
    re.compile(r"^amara\.org", re.IGNORECASE),
    re.compile(r"^联机语音[指令符]*$"),
)

# Reject stray non-ZH/EN scripts (e.g. Cyrillic hallucinations on ambient noise).
_FOREIGN_SCRIPT_RE = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u0E00-\u0E7F\uAC00-\uD7AF]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Common Traditional -> Simplified Chinese characters emitted by Whisper.
_TRAD_TO_SIMP = str.maketrans({
    "鐵": "铁",
    "爐": "炉",
    "礦": "矿",
    "裝": "装",
    "鎬": "镐",
    "劍": "剑",
    "護": "护",
    "這": "这",
    "裡": "里",
    "裏": "里",
    "個": "个",
    "給": "给",
    "嗎": "吗",
    "麼": "么",
    "說": "说",
    "來": "来",
    "點": "点",
    "開": "开",
    "關": "关",
    "當": "当",
    "會": "会",
    "還": "还",
    "從": "从",
    "進": "进",
    "過": "过",
    "對": "对",
    "頭": "头",
    "塊": "块",
    "樹": "树",
    "動": "动",
    "備": "备",
    "確": "确",
    "認": "认",
    "記": "记",
    "錄": "录",
    "鑽": "钻",
    "銅": "铜",
    "木": "木",
    "沒": "没",
    "幫": "帮",
    "們": "们",
    "現": "现",
    "樣": "样",
    "見": "见",
    "與": "与",
    "為": "为",
})

# Light, unambiguous MC homophone corrections for Chinese ASR output.
_MC_HOMOPHONE_FIXES: tuple[tuple[str, str], ...] = (
    ("苦力帕", "苦力怕"),
    ("哭力怕", "苦力怕"),
    ("铁稿", "铁镐"),
    ("石稿", "石镐"),
    ("木稿", "木镐"),
    ("钻石稿", "钻石镐"),
    ("铁钉", "铁锭"),
    ("铁定", "铁锭"),
    ("金钉", "金锭"),
    ("铜钉", "铜锭"),
    ("炉字", "炉子"),
    ("箱字", "箱子"),
    ("圆木", "原木"),
    ("黑耀石", "黑曜石"),
    ("附魔太", "附魔台"),
    ("工作太", "工作台"),
    ("铁头葵", "铁头盔"),
    ("铁护退", "铁护腿"),
    ("铁装架", "铁装甲"),
    ("铁架", "铁甲"),
    ("贴架", "铁甲"),
)

_CHIME_SOUNDS = {
    "start": "/System/Library/Sounds/Tink.aiff",
    "stop": "/System/Library/Sounds/Pop.aiff",
    "error": "/System/Library/Sounds/Basso.aiff",
}


@dataclass(frozen=True)
class VoiceConfig:
    base_url: str = DEFAULT_BASE_URL
    asr_engine: str = "auto"  # auto | mlx | faster-whisper
    model: str = ""
    hotkey: str = DEFAULT_HOTKEY
    language: str = "auto"  # auto | zh | en
    mode: str = "ptt"  # ptt | terminal
    echo_to_chat: bool = True
    chime: bool = True
    tts: bool = True
    tts_engine: str = DEFAULT_TTS_ENGINE  # say | sapi | edge
    tts_rate: int = DEFAULT_TTS_RATE
    sapi_rate: int = DEFAULT_SAPI_RATE
    edge_rate: str = DEFAULT_EDGE_RATE
    tts_voice_zh: str = DEFAULT_EDGE_VOICE_ZH
    tts_voice_en: str = DEFAULT_EDGE_VOICE_EN
    say_voice_zh: str = DEFAULT_SAY_VOICE_ZH
    say_voice_en: str = DEFAULT_SAY_VOICE_EN
    rcon_host: str = "127.0.0.1"
    rcon_port: int | None = None
    rcon_password: str | None = None
    min_duration_s: float = DEFAULT_MIN_DURATION_S
    min_rms: float = DEFAULT_MIN_RMS
    warmup: bool = True
    prompt: str = MC_INITIAL_PROMPT
    poll_interval_s: float = 0.4

    def resolved_asr_engine(self) -> str:
        if self.asr_engine and self.asr_engine != "auto":
            return self.asr_engine
        return default_asr_engine()

    def resolved_model(self) -> str:
        if self.model and self.model.strip():
            return self.model.strip()
        return default_asr_model(self.resolved_asr_engine())


def clean_transcript(raw: str) -> str:
    """Normalize ASR output and drop known Whisper silence/foreign-script hallucinations."""
    cleaned_raw = (raw or "").replace("\ufffd", "").translate(_TRAD_TO_SIMP)
    text = re.sub(r"\s+", " ", cleaned_raw.strip())
    if not text:
        return ""
    if _FOREIGN_SCRIPT_RE.search(text):
        return ""
    for pat in _HALLUCINATION_PATTERNS:
        if pat.search(text):
            return ""
    for wrong, right in _MC_HOMOPHONE_FIXES:
        text = text.replace(wrong, right)
    return text.strip()


def detect_speech_lang(text: str, hint: str | None = None) -> str:
    """Choose 'zh' or 'en' for TTS based on text content and optional Executor hint."""
    if _CJK_RE.search(text):
        return "zh"
    if hint in ("zh", "en"):
        return hint
    return "en"


def compute_rms(samples: Any) -> float:
    """Compute root-mean-square amplitude of a 1-D float audio buffer."""
    if samples is None or len(samples) == 0:
        return 0.0
    try:
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32)
        if arr.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(arr))))
    except Exception:
        total = sum(float(x) * float(x) for x in samples)
        return (total / len(samples)) ** 0.5


_WIN_BEEP_TONES = {
    "start": (880, 65),
    "stop": (660, 65),
    "error": (330, 130),
}


def play_chime(kind: str, *, enabled: bool = True) -> None:
    """Play a subtle non-blocking system sound cue (macOS afplay / Windows winsound)."""
    if not enabled:
        return
    if sys.platform == "win32":
        tone = _WIN_BEEP_TONES.get(kind)
        if not tone:
            return
        freq, dur = tone

        def _beep() -> None:
            try:
                import winsound

                winsound.Beep(freq, dur)
            except Exception:
                pass

        threading.Thread(target=_beep, name="voice-chime", daemon=True).start()
        return
    path = _CHIME_SOUNDS.get(kind)
    if not path or not os.path.exists(path):
        return
    afplay = shutil.which("afplay")
    if not afplay:
        return
    try:
        subprocess.Popen(
            [afplay, "-v", "0.45", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        pass


def discover_local_rcon(
    search_paths: Iterable[Path] | None = None,
) -> tuple[str, int, str] | None:
    """Auto-discover local Minecraft RCON credentials from ``.server/server.properties``."""
    env_pw = os.environ.get("RCON_PASSWORD")
    env_port = os.environ.get("RCON_PORT")
    env_host = os.environ.get("RCON_HOST", "127.0.0.1")
    if env_pw and env_port and env_port.isdigit():
        return (env_host, int(env_port), env_pw)

    candidates = list(search_paths) if search_paths is not None else [
        Path.cwd() / ".server" / "server.properties",
        Path(__file__).resolve().parents[3] / ".server" / "server.properties",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            props: dict[str, str] = {}
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                props[k.strip()] = v.strip()
            if props.get("enable-rcon", "").lower() != "true":
                continue
            pw = props.get("rcon.password", "")
            port_raw = props.get("rcon.port", "25575")
            if pw and port_raw.isdigit():
                return ("127.0.0.1", int(port_raw), pw)
        except OSError:
            continue
    return None


def send_rcon_command(host: str, port: int, password: str, command: str, *, timeout: float = 1.5) -> bool:
    """Send a single Minecraft RCON command over loopback TCP (zero external deps)."""

    def _pack(req_id: int, pkt_type: int, payload: str) -> bytes:
        body = payload.encode("utf-8") + b"\x00\x00"
        return struct.pack("<iii", len(body) + 8, req_id, pkt_type) + body

    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("RCON connection closed")
            buf.extend(chunk)
        return bytes(buf)

    def _read_packet(sock: socket.socket) -> tuple[int, int, str]:
        (length,) = struct.unpack("<i", _recv_exact(sock, 4))
        data = _recv_exact(sock, length)
        req_id, pkt_type = struct.unpack("<ii", data[:8])
        text = data[8:-2].decode("utf-8", errors="replace")
        return req_id, pkt_type, text

    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(_pack(1, 3, password))  # SERVERDATA_AUTH
            auth_id, _, _ = _read_packet(sock)
            if auth_id == -1:
                return False
            sock.sendall(_pack(2, 2, command))  # SERVERDATA_EXECCOMMAND
            _read_packet(sock)
            return True
    except Exception:
        return False


def format_mc_voice_tellraw(sender: str, text: str) -> str:
    """Build a ``tellraw @a`` command displaying the player's speech cleanly in MC chat."""
    payload = [
        {"text": f"<{sender} 🎤> ", "color": "aqua"},
        {"text": text, "color": "white"},
    ]
    return "tellraw @a " + json.dumps(payload, ensure_ascii=False)


class SpeechSynthesizer:
    """Non-blocking TTS speaker supporting neural ``edge-tts`` with macOS ``say`` fallback
    and instant barge-in cancellation.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        engine: str = DEFAULT_TTS_ENGINE,
        rate: int = DEFAULT_TTS_RATE,
        sapi_rate: int = DEFAULT_SAPI_RATE,
        edge_rate: str = DEFAULT_EDGE_RATE,
        voice_zh: str = DEFAULT_EDGE_VOICE_ZH,
        voice_en: str = DEFAULT_EDGE_VOICE_EN,
        say_voice_zh: str = DEFAULT_SAY_VOICE_ZH,
        say_voice_en: str = DEFAULT_SAY_VOICE_EN,
        say_bin: str | None = None,
        afplay_bin: str | None = None,
        powershell_bin: str | None = None,
        ffplay_bin: str | None = None,
    ) -> None:
        self.enabled = enabled
        self.engine = engine
        self.rate = rate
        self.sapi_rate = max(-10, min(10, int(sapi_rate)))
        self.edge_rate = edge_rate
        self.voice_zh = voice_zh
        self.voice_en = voice_en
        self.say_voice_zh = say_voice_zh
        self.say_voice_en = say_voice_en
        self._say_bin = say_bin if say_bin is not None else shutil.which("say")
        self._afplay_bin = afplay_bin if afplay_bin is not None else shutil.which("afplay")
        self._powershell_bin = (
            powershell_bin
            if powershell_bin is not None
            else (shutil.which("powershell") or shutil.which("pwsh"))
        )
        self._ffplay_bin = ffplay_bin if ffplay_bin is not None else shutil.which("ffplay")
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._generation = 0
        self._queue: queue.Queue[tuple[str, str | None] | None] = queue.Queue(maxsize=16)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._edge_loop: asyncio.AbstractEventLoop | None = None
        self._edge_connector: Any = None

    def start(self) -> None:
        if not self.enabled:
            return
        if not any((self._say_bin, self._afplay_bin, self._powershell_bin, self._ffplay_bin)):
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="voice-tts", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.interrupt()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def enqueue(self, text: str, lang_hint: str | None = None) -> None:
        if not self.enabled:
            return
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait((cleaned, lang_hint))
        except queue.Full:
            pass

    def interrupt(self) -> None:
        """Immediately stop any active speech and drain pending utterances (barge-in)."""
        with self._lock:
            self._generation += 1
            proc = self._proc
            self._proc = None
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def select_edge_voice(self, text: str, lang_hint: str | None = None) -> str:
        lang = detect_speech_lang(text, lang_hint)
        return self.voice_zh if lang == "zh" else self.voice_en

    def build_command(self, text: str, lang_hint: str | None = None) -> list[str]:
        """Build macOS ``say`` command."""
        lang = detect_speech_lang(text, lang_hint)
        voice = self.say_voice_zh if lang == "zh" else self.say_voice_en
        return [self._say_bin or "say", "-v", voice, "-r", str(self.rate), text]

    def build_windows_sapi_command(self, text: str, lang_hint: str | None = None) -> list[str]:
        """Build zero-dependency Windows SAPI5 PowerShell speech command (base64-safe)."""
        lang = detect_speech_lang(text, lang_hint)
        culture_prefix = "zh" if lang == "zh" else "en"
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {self.sapi_rate}; "
            f"$v = $s.GetInstalledVoices() | Where-Object {{ $_.Enabled -and $_.VoiceInfo.Culture.Name.ToLower().StartsWith('{culture_prefix}') }} | Select-Object -First 1; "
            "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
            f"$t = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{encoded}')); "
            "$s.Speak($t)"
        )
        return [self._powershell_bin or "powershell", "-NoProfile", "-Command", script]

    def _play_audio_file_cmd(self, audio_path: str) -> list[str] | None:
        if self._afplay_bin:
            return [self._afplay_bin, audio_path]
        if self._ffplay_bin:
            return [self._ffplay_bin, "-nodisp", "-autoexit", "-loglevel", "quiet", audio_path]
        if sys.platform == "win32" and self._powershell_bin:
            b64_path = base64.b64encode(audio_path.encode("utf-8")).decode("ascii")
            script = (
                "Add-Type -AssemblyName PresentationCore; "
                f"$p = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{b64_path}')); "
                "$m = New-Object System.Windows.Media.MediaPlayer; "
                "$m.Open([Uri]$p); $m.Play(); "
                "Start-Sleep -Milliseconds 250; "
                "while (-not $m.NaturalDuration.HasTimeSpan) { Start-Sleep -Milliseconds 100 }; "
                "while ($m.Position -lt $m.NaturalDuration.TimeSpan) { Start-Sleep -Milliseconds 100 }; "
                "$m.Close()"
            )
            return [self._powershell_bin, "-NoProfile", "-Command", script]
        return None

    def _ensure_edge_runtime(self) -> tuple[asyncio.AbstractEventLoop, Any]:
        import aiohttp

        if self._edge_loop is None or self._edge_loop.is_closed():
            self._edge_loop = asyncio.new_event_loop()
            self._edge_connector = None
        if self._edge_connector is None or self._edge_connector.closed:
            async def _make_conn() -> Any:
                return aiohttp.TCPConnector(family=socket.AF_INET, limit=4)

            self._edge_connector = self._edge_loop.run_until_complete(_make_conn())
        return self._edge_loop, self._edge_connector

    def _close_edge_runtime(self) -> None:
        if self._edge_loop is not None and not self._edge_loop.is_closed():
            if self._edge_connector is not None and not self._edge_connector.closed:
                try:
                    self._edge_loop.run_until_complete(self._edge_connector.close())
                except Exception:
                    pass
            try:
                self._edge_loop.close()
            except Exception:
                pass
        self._edge_connector = None
        self._edge_loop = None

    def _synthesize_edge(self, text: str, voice: str, out_path: str, *, timeout_s: float = 10.0) -> bool:
        import edge_tts

        try:
            loop, connector = self._ensure_edge_runtime()

            async def _save() -> None:
                comm = edge_tts.Communicate(
                    text,
                    voice=voice,
                    rate=self.edge_rate,
                    connector=connector,
                )
                await asyncio.wait_for(comm.save(out_path), timeout=timeout_s)

            loop.run_until_complete(_save())
            return os.path.exists(out_path) and os.path.getsize(out_path) > 0
        except Exception:
            return False

    def _play_cmd(self, cmd: list[str], gen: int) -> None:
        with self._lock:
            if gen != self._generation or self._stop_event.is_set():
                return
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                return
            self._proc = proc
        proc.wait()
        with self._lock:
            if self._proc is proc:
                self._proc = None

    def _speak_one(self, text: str, lang_hint: str | None) -> None:
        with self._lock:
            gen = self._generation

        if self.engine == "edge":
            fd, tmp_path = tempfile.mkstemp(prefix="mc-tts-", suffix=".mp3")
            os.close(fd)
            try:
                play_cmd = self._play_audio_file_cmd(tmp_path)
                if play_cmd and self._synthesize_edge(text, self.select_edge_voice(text, lang_hint), tmp_path):
                    self._play_cmd(play_cmd, gen)
                    return
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        if self.engine == "sapi" or (sys.platform == "win32" and not self._say_bin):
            if self._powershell_bin:
                self._play_cmd(self.build_windows_sapi_command(text, lang_hint), gen)
                return

        if self._say_bin:
            self._play_cmd(self.build_command(text, lang_hint), gen)

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    item = self._queue.get(timeout=0.3)
                except queue.Empty:
                    continue
                if item is None:
                    break
                text, lang_hint = item
                self._speak_one(text, lang_hint)
        finally:
            self._close_edge_runtime()


class Transcriber(Protocol):
    def transcribe(self, audio: Any) -> str: ...
    def warmup(self) -> None: ...


class MlxWhisperTranscriber:
    """Local Apple Silicon ASR backed by ``mlx-whisper``."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        language: str = "auto",
        prompt: str = MC_INITIAL_PROMPT,
    ) -> None:
        self.model = model
        self.language = language
        self.prompt = prompt

    def _whisper_language(self) -> str | None:
        return self.language if self.language in ("zh", "en") else None

    def warmup(self) -> None:
        import mlx_whisper
        import numpy as np

        silence = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        mlx_whisper.transcribe(
            silence,
            path_or_hf_repo=self.model,
            language=self._whisper_language(),
            initial_prompt=self.prompt,
            condition_on_previous_text=False,
            fp16=True,
        )

    def transcribe(self, audio: Any) -> str:
        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.model,
            language=self._whisper_language(),
            initial_prompt=self.prompt,
            condition_on_previous_text=False,
            fp16=True,
        )
        raw_text = str(result.get("text", "") if isinstance(result, dict) else "")
        return clean_transcript(raw_text)


class FasterWhisperTranscriber:
    """Cross-platform local ASR backed by ``faster-whisper`` (Windows/Linux CUDA or CPU)."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_FASTER_WHISPER_CPU_MODEL,
        language: str = "auto",
        prompt: str = MC_INITIAL_PROMPT,
    ) -> None:
        self.model_name = model
        self.language = language
        self.prompt = prompt
        self._model: Any = None
        self._lock = threading.Lock()

    def _whisper_language(self) -> str | None:
        return self.language if self.language in ("zh", "en") else None

    def _ensure_loaded(self) -> Any:
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                use_cuda = _has_cuda_device()
                device = "cuda" if use_cuda else "cpu"
                compute_type = "float16" if use_cuda else "int8"
                self._model = WhisperModel(
                    self.model_name,
                    device=device,
                    compute_type=compute_type,
                )
            return self._model

    def warmup(self) -> None:
        self._ensure_loaded()

    def transcribe(self, audio: Any) -> str:
        import numpy as np

        model = self._ensure_loaded()
        arr = np.asarray(audio, dtype=np.float32)
        segments, _info = model.transcribe(
            arr,
            language=self._whisper_language(),
            initial_prompt=self.prompt,
            condition_on_previous_text=False,
            vad_filter=True,
        )
        raw_text = " ".join(str(getattr(seg, "text", "") or "").strip() for seg in segments)
        return clean_transcript(raw_text)


def create_transcriber(config: VoiceConfig) -> Transcriber:
    engine = config.resolved_asr_engine()
    model = config.resolved_model()
    if engine == "mlx":
        return MlxWhisperTranscriber(model=model, language=config.language, prompt=config.prompt)
    return FasterWhisperTranscriber(model=model, language=config.language, prompt=config.prompt)


class ExecutorVoiceClient:
    """HTTP client talking to Executor's ``POST /voice`` and ``GET /bot-replies``."""

    def __init__(self, base_url: str, *, client: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=5.0, trust_env=False)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def send_voice(self, text: str, *, echo_to_chat: bool = True) -> dict[str, Any]:
        resp = self._client.post(
            f"{self.base_url}/voice",
            json={"text": text, "echoToChat": echo_to_chat},
        )
        resp.raise_for_status()
        return resp.json()

    def fetch_bot_replies(self, after: int, *, limit: int = 20) -> tuple[list[dict[str, Any]], int]:
        resp = self._client.get(
            f"{self.base_url}/bot-replies",
            params={"after": after, "limit": limit},
        )
        resp.raise_for_status()
        data = resp.json()
        replies = data.get("replies") if isinstance(data, dict) else []
        next_cursor = int(data.get("nextCursor", after)) if isinstance(data, dict) else after
        return (replies if isinstance(replies, list) else []), next_cursor


class BotReplyPoller:
    """Polls ``GET /bot-replies`` and forwards new bot messages to TTS + logger."""

    def __init__(
        self,
        bridge: ExecutorVoiceClient,
        tts: SpeechSynthesizer,
        *,
        poll_interval_s: float = 0.4,
        on_reply: Callable[[str, str], None] | None = None,
    ) -> None:
        self._bridge = bridge
        self._tts = tts
        self._poll_interval_s = poll_interval_s
        self._on_reply = on_reply
        self._cursor: int | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._edge_loop: asyncio.AbstractEventLoop | None = None
        self._edge_connector: Any = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="voice-reply-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def poll_once(self) -> list[dict[str, Any]]:
        if self._cursor is None:
            # Prime cursor to latest so historical replies before startup aren't replayed.
            _, next_cursor = self._bridge.fetch_bot_replies(0, limit=100)
            self._cursor = next_cursor
            return []
        replies, next_cursor = self._bridge.fetch_bot_replies(self._cursor, limit=20)
        self._cursor = next_cursor
        for entry in replies:
            text = str(entry.get("text", "")).strip()
            lang = str(entry.get("lang", "")).strip() or None
            if not text:
                continue
            if self._on_reply:
                self._on_reply(text, lang or "auto")
            self._tts.enqueue(text, lang)
        return replies

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception:
                # Executor may be restarting or standing by; retry quietly.
                pass
            self._stop_event.wait(self._poll_interval_s)


class AudioRecorder:
    """Simple start/stop 16 kHz mono float32 recorder using ``sounddevice``."""

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._chunks: list[Any] = []
        self._stream: Any = None
        self._recording = False

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> bool:
        import sounddevice as sd

        with self._lock:
            if self._recording:
                return False
            self._chunks = []

            def _callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
                del frames, time_info, status
                self._chunks.append(indata[:, 0].copy())

            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                callback=_callback,
            )
            self._stream.start()
            self._recording = True
            return True

    def stop(self) -> Any:
        import numpy as np

        with self._lock:
            if not self._recording:
                return np.zeros(0, dtype=np.float32)
            self._recording = False
            stream = self._stream
            self._stream = None
            chunks = self._chunks
            self._chunks = []
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks, axis=0)


def resolve_ptt_key(name: str) -> Any:
    """Resolve a human-readable hotkey name (e.g. 'alt_r', 'f8') to a pynput Key."""
    from pynput import keyboard

    normalized = name.strip().lower()
    aliases = {
        "right_option": "alt_r",
        "right_alt": "alt_r",
        "option_r": "alt_r",
        "right_cmd": "cmd_r",
        "right_command": "cmd_r",
        "right_ctrl": "ctrl_r",
        "right_control": "ctrl_r",
        "left_option": "alt_l",
        "left_alt": "alt_l",
    }
    attr = aliases.get(normalized, normalized)
    if hasattr(keyboard.Key, attr):
        return getattr(keyboard.Key, attr)
    if len(attr) == 1:
        return keyboard.KeyCode.from_char(attr)
    raise ValueError(
        f"Unknown hotkey {name!r}. Try one of: alt_r, cmd_r, ctrl_r, f8, f9, caps_lock."
    )


class VoiceDaemon:
    """Coordinates PTT recording, local MLX Whisper ASR, bridge injection, MC chat echo, and TTS."""

    def __init__(
        self,
        config: VoiceConfig,
        *,
        transcriber: Transcriber | None = None,
        bridge: ExecutorVoiceClient | None = None,
        tts: SpeechSynthesizer | None = None,
        recorder: AudioRecorder | None = None,
        rcon_sender: Callable[[str, str], bool] | None = None,
    ) -> None:
        self.config = config
        self.transcriber = transcriber or create_transcriber(config)
        self.bridge = bridge or ExecutorVoiceClient(config.base_url)
        self.tts = tts or SpeechSynthesizer(
            enabled=config.tts,
            engine=config.tts_engine,
            rate=config.tts_rate,
            sapi_rate=config.sapi_rate,
            edge_rate=config.edge_rate,
            voice_zh=config.tts_voice_zh,
            voice_en=config.tts_voice_en,
            say_voice_zh=config.say_voice_zh,
            say_voice_en=config.say_voice_en,
        )
        self.recorder = recorder or AudioRecorder(sample_rate=SAMPLE_RATE)
        self._rcon_cfg: tuple[str, int, str] | None = None
        if config.rcon_port and config.rcon_password:
            self._rcon_cfg = (config.rcon_host, config.rcon_port, config.rcon_password)
        else:
            self._rcon_cfg = discover_local_rcon()
        self._rcon_sender = rcon_sender
        self.poller = BotReplyPoller(
            self.bridge,
            self.tts,
            poll_interval_s=config.poll_interval_s,
            on_reply=lambda text, _lang: print(f"[Bot -> TTS] {text}", flush=True),
        )
        self._work_queue: queue.Queue[Any] = queue.Queue(maxsize=4)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    def _echo_to_mc_rcon(self, sender: str, text: str) -> bool:
        if self._rcon_sender is not None:
            return self._rcon_sender(sender, text)
        if self._rcon_cfg is None:
            return False
        host, port, pw = self._rcon_cfg
        return send_rcon_command(host, port, pw, format_mc_voice_tellraw(sender, text))

    def process_audio(self, samples: Any) -> str | None:
        """Validate, transcribe, display in MC chat, and forward one recorded utterance."""
        duration_s = len(samples) / float(SAMPLE_RATE) if samples is not None else 0.0
        if duration_s < self.config.min_duration_s:
            return None
        rms = compute_rms(samples)
        if rms < self.config.min_rms:
            print(f"[Voice] (too quiet: {duration_s:.2f}s, rms={rms:.4f})", flush=True)
            return None

        t0 = time.monotonic()
        transcript = self.transcriber.transcribe(samples)
        asr_ms = int((time.monotonic() - t0) * 1000)
        if not transcript:
            print(f"[Voice] (no speech recognized in {duration_s:.2f}s, {asr_ms}ms)", flush=True)
            return None

        print(f"[Voice -> Bot] ({duration_s:.1f}s, ASR {asr_ms}ms) {transcript}", flush=True)
        # Prefer RCON tellraw so MC chat shows `<player 🎤> text` without `<Companion>` prefix.
        # If RCON is unavailable, let Executor echo `[player 🎤] text` to MC chat as fallback.
        use_executor_echo = False
        if self.config.echo_to_chat:
            sender_hint = os.environ.get("HOST_PLAYER", "Player")
            rcon_ok = self._echo_to_mc_rcon(sender_hint, transcript)
            use_executor_echo = not rcon_ok
        try:
            self.bridge.send_voice(transcript, echo_to_chat=use_executor_echo)
        except Exception as exc:
            print(f"[Voice] Failed to send to Executor ({self.config.base_url}): {exc}", flush=True)
            play_chime("error", enabled=self.config.chime)
            return None
        return transcript

    def _on_ptt_press(self) -> None:
        if self.recorder.is_recording:
            return
        # Barge-in: stop bot TTS immediately so mic doesn't capture bot voice.
        self.tts.interrupt()
        try:
            started = self.recorder.start()
        except Exception as exc:
            print(f"[Voice] Mic error: {exc}", flush=True)
            play_chime("error", enabled=self.config.chime)
            return
        if started:
            play_chime("start", enabled=self.config.chime)
            print("[Voice] Recording...", flush=True)

    def _on_ptt_release(self) -> None:
        if not self.recorder.is_recording:
            return
        samples = self.recorder.stop()
        play_chime("stop", enabled=self.config.chime)
        try:
            self._work_queue.put_nowait(samples)
        except queue.Full:
            print("[Voice] Busy transcribing previous clip; dropped latest.", flush=True)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                samples = self._work_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if samples is None:
                break
            try:
                self.process_audio(samples)
            except Exception as exc:
                print(f"[Voice] Transcription error: {exc}", flush=True)
                play_chime("error", enabled=self.config.chime)

    def run(self) -> None:
        if not self.config.tts:
            tts_desc = "off"
        elif self.config.tts_engine == "say":
            tts_desc = f"say:{self.config.say_voice_zh}"
        elif self.config.tts_engine == "sapi":
            tts_desc = "sapi:system-zh/en"
        else:
            tts_desc = f"{self.config.tts_engine}:{self.config.tts_voice_zh}"
        echo_desc = (
            "rcon-tellraw"
            if (self.config.echo_to_chat and self._rcon_cfg is not None)
            else ("bot-chat" if self.config.echo_to_chat else "off")
        )
        asr_engine = self.config.resolved_asr_engine()
        asr_model = self.config.resolved_model()
        print(
            f"[Voice] Starting mc-companion voice daemon "
            f"(mode={self.config.mode}, hotkey={self.config.hotkey}, "
            f"asr={asr_engine}:{asr_model}, lang={self.config.language}, "
            f"tts={tts_desc}, mc_echo={echo_desc})",
            flush=True,
        )
        print(f"[Voice] Bridge: {self.config.base_url}", flush=True)

        if self.config.warmup:
            print(f"[Voice] Warming up local {asr_engine} model ({asr_model})...", flush=True)
            t0 = time.monotonic()
            self.transcriber.warmup()
            print(f"[Voice] Model ready in {time.monotonic() - t0:.1f}s.", flush=True)

        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="voice-asr", daemon=True)
        self._worker_thread.start()
        self.tts.start()
        self.poller.start()

        try:
            if self.config.mode == "terminal":
                self._run_terminal_loop()
            else:
                self._run_ptt_loop()
        finally:
            self.shutdown()

    def _run_ptt_loop(self) -> None:
        from pynput import keyboard

        target_key = resolve_ptt_key(self.config.hotkey)
        print(
            f"[Voice] Ready! Hold [{self.config.hotkey}] to speak, release to send. Ctrl+C to quit.",
            flush=True,
        )
        if sys.platform == "darwin":
            print(
                "[Voice] macOS tip: if the hotkey does not respond while Minecraft is focused, "
                "grant Input Monitoring / Accessibility permission to your terminal app in "
                "System Settings -> Privacy & Security.",
                flush=True,
            )
        elif sys.platform == "win32":
            print(
                "[Voice] Windows tip: if the hotkey does not respond while Minecraft is focused, "
                "run your terminal with the same privilege level as Minecraft (or try --hotkey f8).",
                flush=True,
            )

        def on_press(key: Any) -> None:
            if key == target_key:
                self._on_ptt_press()

        def on_release(key: Any) -> None:
            if key == target_key:
                self._on_ptt_release()

        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
        try:
            while not self._stop_event.is_set() and listener.is_alive():
                self._stop_event.wait(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            listener.stop()

    def _run_terminal_loop(self) -> None:
        print(
            "[Voice] Terminal mode ready! Press Enter to start recording, Enter again to send. Ctrl+C to quit.",
            flush=True,
        )
        try:
            while not self._stop_event.is_set():
                input()
                self._on_ptt_press()
                input()
                self._on_ptt_release()
        except (EOFError, KeyboardInterrupt):
            pass

    def shutdown(self) -> None:
        self._stop_event.set()
        if self.recorder.is_recording:
            self.recorder.stop()
        self.poller.stop()
        self.tts.stop()
        try:
            self._work_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self.bridge.close()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def parse_args(argv: Iterable[str] | None = None) -> VoiceConfig:
    parser = argparse.ArgumentParser(
        description="Push-to-Talk local voice input + natural TTS daemon for mc-companion",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("MC_BRIDGE_URL", DEFAULT_BASE_URL),
        help=f"Executor HTTP bridge URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--asr-engine",
        default=os.environ.get("MC_VOICE_ASR_ENGINE", "auto"),
        choices=["auto", "mlx", "faster-whisper"],
        help="Local ASR backend: auto (mlx on Apple Silicon, faster-whisper on Windows/Linux), mlx, or faster-whisper",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MC_VOICE_MODEL", ""),
        help="Whisper HuggingFace repo/size (default: auto-selected per ASR engine)",
    )
    parser.add_argument(
        "--hotkey",
        default=os.environ.get("MC_VOICE_HOTKEY", DEFAULT_HOTKEY),
        help=f"Push-to-talk key name (default: {DEFAULT_HOTKEY}, e.g. alt_r, cmd_r, f8)",
    )
    parser.add_argument(
        "--language",
        default=os.environ.get("MC_VOICE_LANG", os.environ.get("MC_LANG", "auto")),
        choices=["auto", "zh", "en"],
        help="ASR language hint: auto, zh, or en (default: auto)",
    )
    parser.add_argument(
        "--mode",
        default=os.environ.get("MC_VOICE_MODE", "ptt"),
        choices=["ptt", "terminal"],
        help="Input trigger mode: ptt (global hotkey) or terminal (Enter toggle)",
    )
    echo_group = parser.add_mutually_exclusive_group()
    echo_group.add_argument(
        "--echo-to-chat",
        dest="echo_to_chat",
        action="store_true",
        default=_env_bool("MC_VOICE_ECHO_CHAT", True),
        help="Display recognized player speech in Minecraft chat (default: enabled)",
    )
    echo_group.add_argument(
        "--no-echo-to-chat",
        dest="echo_to_chat",
        action="store_false",
        help="Do not echo recognized speech into Minecraft chat",
    )
    parser.add_argument(
        "--no-chime",
        action="store_true",
        default=not _env_bool("MC_VOICE_CHIME", True),
        help="Disable start/stop audio chimes",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        default=not _env_bool("MC_VOICE_TTS", True),
        help="Disable TTS playback of bot replies",
    )
    parser.add_argument(
        "--tts-engine",
        default=os.environ.get("MC_TTS_ENGINE", DEFAULT_TTS_ENGINE),
        choices=["say", "sapi", "edge"],
        help=f"TTS backend: say (macOS local), sapi (Windows local SAPI5), or edge (cloud neural) (default: {DEFAULT_TTS_ENGINE})",
    )
    parser.add_argument(
        "--tts-rate",
        type=int,
        default=int(os.environ.get("MC_TTS_RATE", str(DEFAULT_TTS_RATE))),
        help=f"macOS say speaking rate in words/min (default: {DEFAULT_TTS_RATE})",
    )
    parser.add_argument(
        "--edge-rate",
        default=os.environ.get("MC_TTS_EDGE_RATE", DEFAULT_EDGE_RATE),
        help=f"edge-tts speaking rate adjustment (default: {DEFAULT_EDGE_RATE.replace('%', '%%')})",
    )
    parser.add_argument(
        "--tts-voice-zh",
        default=os.environ.get("MC_TTS_VOICE_ZH", DEFAULT_EDGE_VOICE_ZH),
        help=f"Neural Chinese voice for edge-tts (default: {DEFAULT_EDGE_VOICE_ZH}, e.g. zh-CN-YunxiNeural)",
    )
    parser.add_argument(
        "--tts-voice-en",
        default=os.environ.get("MC_TTS_VOICE_EN", DEFAULT_EDGE_VOICE_EN),
        help=f"Neural English voice for edge-tts (default: {DEFAULT_EDGE_VOICE_EN})",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        default=not _env_bool("MC_VOICE_WARMUP", True),
        help="Skip model warmup on startup",
    )
    ns = parser.parse_args(list(argv) if argv is not None else None)
    return VoiceConfig(
        base_url=ns.base_url,
        asr_engine=ns.asr_engine,
        model=ns.model,
        hotkey=ns.hotkey,
        language=ns.language,
        mode=ns.mode,
        echo_to_chat=ns.echo_to_chat,
        chime=not ns.no_chime,
        tts=not ns.no_tts,
        tts_engine=ns.tts_engine,
        tts_rate=ns.tts_rate,
        edge_rate=ns.edge_rate,
        tts_voice_zh=ns.tts_voice_zh,
        tts_voice_en=ns.tts_voice_en,
        warmup=not ns.no_warmup,
    )


def main(argv: Iterable[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    config = parse_args(argv)
    daemon = VoiceDaemon(config)

    def _handle_sig(_signum: int, _frame: Any) -> None:
        daemon._stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        try:
            signal.signal(signal.SIGTERM, _handle_sig)
        except (OSError, ValueError):
            pass
    daemon.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
