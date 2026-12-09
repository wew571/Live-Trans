import json

from core.live import live_perf


def test_live_perf_is_noop_when_disabled(tmp_path, monkeypatch):
    monkeypatch.delenv("LIVE_TIMING_LOG", raising=False)
    monkeypatch.delenv("LIVE_TIMING_LOG_PATH", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    assert live_perf.is_enabled() is False
    live_perf.record("ocr_end", duration_ms=12.5)
    assert not live_perf.default_log_path().exists()


def test_live_perf_writes_jsonl_when_enabled(tmp_path, monkeypatch):
    target = tmp_path / "perf" / "timings.jsonl"
    monkeypatch.setenv("LIVE_TIMING_LOG", "1")
    monkeypatch.setenv("LIVE_TIMING_LOG_PATH", str(target))

    assert live_perf.is_enabled() is True
    live_perf.record("qwen_complete", prompt_ms=42.1, predicted_n=18, ignored=None)
    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["event"] == "qwen_complete"
    assert entry["prompt_ms"] == 42.1
    assert entry["predicted_n"] == 18
    assert "ignored" not in entry
    assert isinstance(entry["ts"], float) and isinstance(entry["mono"], float)
