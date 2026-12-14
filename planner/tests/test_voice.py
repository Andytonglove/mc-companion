from __future__ import annotations

import json
import httpx
import pytest

from mc_planner.voice import (
    BotReplyPoller,
    ExecutorVoiceClient,
    SAMPLE_RATE,
    SpeechSynthesizer,
    VoiceConfig,
    VoiceDaemon,
    clean_transcript,
    compute_rms,
    default_asr_engine,
    default_tts_engine,
    detect_speech_lang,
    format_mc_voice_tellraw,
    parse_args,
)


def test_clean_transcript_filters_hallucinations_and_fixes_mc_terms():
    assert clean_transcript("") == ""
    assert clean_transcript("   ...  ") == ""
    assert clean_transcript("字幕由某社区提供") == ""
    assert clean_transcript("Thanks for watching!") == ""
    assert clean_transcript("谢谢观看") == ""
    assert clean_transcript("联机语音符") == ""
    assert clean_transcript("и вов了") == ""
    assert clean_transcript("小心苦力帕，帮我做把铁稿") == "小心苦力怕，帮我做把铁镐"
    assert clean_transcript("帮我砍点圆木做工作太") == "帮我砍点原木做工作台"
    assert clean_transcript("炉字和箱字里都有铁钉") == "炉子和箱子里都有铁锭"
    assert clean_transcript("鐵箱子里有鐵吗?") == "铁箱子里有铁吗?"
    assert clean_transcript("给我个铁胸甲\ufffd。") == "给我个铁胸甲。"
    assert clean_transcript("把铁装架给我，还有什么贴架?") == "把铁装甲给我，还有什么铁甲?"
    assert clean_transcript("  come   here  ") == "come here"


def test_detect_speech_lang():
    assert detect_speech_lang("好的，我马上去挖铁矿") == "zh"
    assert detect_speech_lang("On my way to mine iron ore", "en") == "en"
    assert detect_speech_lang("ok", "zh") == "zh"
    assert detect_speech_lang("hello", None) == "en"


def test_compute_rms():
    assert compute_rms([]) == 0.0
    assert compute_rms([0.0, 0.0, 0.0]) == 0.0
    assert pytest.approx(compute_rms([0.5, -0.5, 0.5, -0.5]), rel=1e-5) == 0.5


def test_speech_synthesizer_selects_neural_and_fallback_voices():
    tts = SpeechSynthesizer(
        enabled=True,
        engine="edge",
        rate=200,
        voice_zh="zh-CN-XiaoxiaoNeural",
        voice_en="en-US-AriaNeural",
        say_voice_zh="Tingting",
        say_voice_en="Samantha",
        say_bin="/usr/bin/say",
    )
    assert tts.select_edge_voice("收到，马上过来") == "zh-CN-XiaoxiaoNeural"
    assert tts.select_edge_voice("Got it, coming now", "en") == "en-US-AriaNeural"
    assert tts.build_command("收到，马上过来") == ["/usr/bin/say", "-v", "Tingting", "-r", "200", "收到，马上过来"]
    assert tts.build_command("Got it, coming now", "en") == [
        "/usr/bin/say",
        "-v",
        "Samantha",
        "-r",
        "200",
        "Got it, coming now",
    ]


def test_format_mc_voice_tellraw():
    cmd = format_mc_voice_tellraw("sharedcare", "帮我做一套铁装备")
    assert cmd.startswith("tellraw @a ")
    parsed = json.loads(cmd[len("tellraw @a ") :])
    assert parsed[0]["text"] == "<sharedcare 🎤> "
    assert parsed[1]["text"] == "帮我做一套铁装备"


def test_executor_voice_client_and_reply_poller():
    sent_payloads: list[dict] = []
    replies_store = [
        {"seq": 1, "ts": 1000, "text": "旧消息", "lang": "zh"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/voice":
            payload = json.loads(request.read().decode("utf-8"))
            sent_payloads.append(payload)
            return httpx.Response(200, json={"ok": True, "accepted": True, "text": payload["text"]})
        if request.method == "GET" and request.url.path == "/bot-replies":
            after = int(request.url.params.get("after", "0"))
            items = [r for r in replies_store if r["seq"] > after]
            next_cursor = items[-1]["seq"] if items else max(after, replies_store[-1]["seq"])
            return httpx.Response(200, json={"replies": items, "nextCursor": next_cursor})
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    bridge = ExecutorVoiceClient("http://127.0.0.1:8766", client=http_client)

    res = bridge.send_voice("帮我挖点铁矿", echo_to_chat=True)
    assert res["ok"] is True
    assert sent_payloads == [{"text": "帮我挖点铁矿", "echoToChat": True}]

    spoken: list[tuple[str, str | None]] = []

    class DummyTTS(SpeechSynthesizer):
        def enqueue(self, text: str, lang_hint: str | None = None) -> None:
            spoken.append((text, lang_hint))

    poller = BotReplyPoller(bridge, DummyTTS(enabled=False))
    # First poll primes cursor to seq=1 without replaying historical message.
    assert poller.poll_once() == []
    assert spoken == []

    # Second poll picks up newly emitted bot replies.
    replies_store.append({"seq": 2, "ts": 2000, "text": "好的，我这就去挖铁矿。", "lang": "zh"})
    got = poller.poll_once()
    assert len(got) == 1
    assert spoken == [("好的，我这就去挖铁矿。", "zh")]


def test_voice_daemon_process_audio_gates_and_mc_chat_echo():
    forwarded: list[tuple[str, bool]] = []
    rcon_calls: list[tuple[str, str]] = []

    class FakeTranscriber:
        def __init__(self, output: str) -> None:
            self.output = output

        def warmup(self) -> None:
            pass

        def transcribe(self, audio) -> str:
            return clean_transcript(self.output)

    class FakeBridge:
        def send_voice(self, text: str, *, echo_to_chat: bool = True) -> dict:
            forwarded.append((text, echo_to_chat))
            return {"ok": True}

        def close(self) -> None:
            pass

    cfg = VoiceConfig(chime=False, tts=False, warmup=False, echo_to_chat=True, min_duration_s=0.25, min_rms=0.01)
    daemon = VoiceDaemon(
        cfg,
        transcriber=FakeTranscriber("帮我做把铁稿"),
        bridge=FakeBridge(),  # type: ignore[arg-type]
        rcon_sender=lambda sender, text: (rcon_calls.append((sender, text)) or True),
    )

    # Too short -> ignored
    assert daemon.process_audio([0.2] * 100) is None
    assert forwarded == []

    # Too quiet -> ignored
    assert daemon.process_audio([0.0001] * (SAMPLE_RATE // 2)) is None
    assert forwarded == []

    # Loud enough and long enough -> RCON echo succeeds, so executor echo is false (no duplicate)
    result = daemon.process_audio([0.1] * (SAMPLE_RATE // 2))
    assert result == "帮我做把铁镐"
    assert len(rcon_calls) == 1 and rcon_calls[0][1] == "帮我做把铁镐"
    assert forwarded == [("帮我做把铁镐", False)]

    # When RCON fails -> falls back to executor echoToChat=True
    daemon_fallback = VoiceDaemon(
        cfg,
        transcriber=FakeTranscriber("炉字里有铁钉"),
        bridge=FakeBridge(),  # type: ignore[arg-type]
        rcon_sender=lambda _s, _t: False,
    )
    assert daemon_fallback.process_audio([0.1] * (SAMPLE_RATE // 2)) == "炉子里有铁锭"
    assert forwarded[-1] == ("炉子里有铁锭", True)


def test_parse_args_defaults_and_overrides():
    default_cfg = parse_args([])
    assert default_cfg.echo_to_chat is True
    assert default_cfg.tts_engine in ("say", "sapi", "edge")
    assert default_cfg.asr_engine == "auto"

    cfg = parse_args(
        [
            "--hotkey",
            "f8",
            "--language",
            "zh",
            "--asr-engine",
            "faster-whisper",
            "--no-tts",
            "--no-chime",
            "--no-echo-to-chat",
            "--tts-engine",
            "sapi",
        ]
    )
    assert cfg.hotkey == "f8"
    assert cfg.language == "zh"
    assert cfg.asr_engine == "faster-whisper"
    assert cfg.tts is False
    assert cfg.tts_engine == "sapi"
    assert cfg.chime is False
    assert cfg.echo_to_chat is False


def test_cross_platform_windows_defaults_and_sapi_command():
    assert default_asr_engine(sys_platform="win32", machine="AMD64") == "faster-whisper"
    assert default_asr_engine(sys_platform="darwin", machine="arm64") == "mlx"
    assert default_asr_engine(sys_platform="linux", machine="x86_64") == "faster-whisper"
    assert default_tts_engine(sys_platform="win32") == "sapi"
    assert default_tts_engine(sys_platform="darwin") == "say"

    tts = SpeechSynthesizer(enabled=True, engine="sapi", sapi_rate=2, powershell_bin="powershell.exe")
    cmd_zh = tts.build_windows_sapi_command("收到，我这就去挖铁矿！")
    assert cmd_zh[:3] == ["powershell.exe", "-NoProfile", "-Command"]
    assert "System.Speech" in cmd_zh[3]
    assert "StartsWith('zh')" in cmd_zh[3]

    cmd_en = tts.build_windows_sapi_command("On my way!", "en")
    assert "StartsWith('en')" in cmd_en[3]
