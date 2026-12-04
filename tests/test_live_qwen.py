from pathlib import Path
from unittest.mock import Mock

import pytest


def test_prelaunched_qwen_waits_for_readiness_before_first_translation(tmp_path, monkeypatch):
    from core import live_qwen

    model, server = tmp_path / "model.gguf", tmp_path / "llama-server.exe"
    model.touch()
    server.touch()
    process = Mock()
    process.poll.return_value = None
    popen = Mock(return_value=process)
    monkeypatch.setattr(live_qwen.subprocess, "Popen", popen)
    monkeypatch.setattr(live_qwen, "_kill_with_worker", lambda _: None)
    requests = []

    def request(endpoint, payload=None, *, timeout=90):
        requests.append(endpoint)
        if endpoint == "/health":
            return {"status": "ok"}
        assert requests[0] == "/health"
        return {"choices": [{"message": {"content": "Cài đặt"}}]}

    translator = live_qwen.QwenTranslator(model, server, 3000)
    monkeypatch.setattr(translator, "_request", request)
    try:
        translator.launch()
        assert requests == []
        assert translator(["設定"]) == ["Cài đặt"]
        assert translator(["設定"]) == ["Cài đặt"]
        assert requests == ["/health", "/v1/chat/completions", "/v1/chat/completions"]
        popen.assert_called_once()
    finally:
        translator.close()


def test_qwen_sends_text_without_thinking_and_preserves_positions(monkeypatch):
    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000, rules="Giữ tên nhân vật.\nXưng tôi.",
    )
    start = Mock()
    request = Mock(side_effect=[
        {"choices": [{"message": {"content": "Cài đặt"}}], "usage": {"total_tokens": 199}},
        {"choices": [{"message": {"content": "Tiếp tục"}}], "usage": {"total_tokens": 2255}},
    ])
    monkeypatch.setattr(translator, "_start", start)
    monkeypatch.setattr(translator, "_request", request)
    assert translator(["設定\nです", "", "Continue", "한글"]) == ["Cài đặt", "", "Tiếp tục", ""]
    assert translator.last_token_count == 2255
    start.assert_called_once()
    for call, source in zip(request.call_args_list, ["設定\nです", "Continue"], strict=True):
        endpoint, payload = call.args
        assert endpoint == "/v1/chat/completions"
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        system, dialogue = payload["messages"]
        assert "Giữ tên nhân vật.\nXưng tôi." in system["content"]
        assert dialogue["content"].endswith(source)
    assert translator(["한글"]) == [""]
    assert translator.last_token_count is None


def test_qwen_uses_only_the_base_prompt_when_no_rule_is_selected(monkeypatch):
    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    request = Mock(return_value={"choices": [{"message": {"content": "Tiếp tục"}}]})
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)
    translator(["Continue"])
    prompt = request.call_args.args[1]["messages"][0]["content"]
    assert prompt.splitlines() == [
        "Dịch lời thoại tiếng Nhật hoặc tiếng Anh sang phụ đề tiếng Việt tự nhiên, sát ý.",
        "Đầu vào là tên người nói và các dòng OCR thuộc một lượt thoại. Đọc các dòng như một đoạn liên tục.",
        "Chỉ trả về bản dịch của lời thoại, bỏ nhãn tên người nói. Giữ sắc thái, ngập ngừng và dấu ngoặc độc thoại nếu có.",
        "Không tự thêm chủ ngữ, sự kiện hay lời giải thích khi bản gốc mơ hồ.",
    ]


def test_qwen_rejects_thinking_in_the_response(monkeypatch):
    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", Mock(return_value={
        "choices": [{"message": {"content": "Tin nhắn", "reasoning_content": "Thinking"}}],
    }))
    with pytest.raises(RuntimeError, match="thinking"):
        translator(["Message"])


def test_long_ocr_gets_more_output_tokens_and_marks_a_truncated_translation(monkeypatch):
    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    request = Mock(return_value={
        "choices": [{"message": {"content": "Bản dịch còn thiếu"}, "finish_reason": "length"}],
    })
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)
    assert translator(["Dialogue from OCR. " * 15]) == ["Bản dịch còn thiếu…"]
    assert request.call_args.args[1]["max_tokens"] > 132

def test_contextual_qwen_uses_recent_dialogue_and_current_crop_rules(monkeypatch):
    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000,
        rules="Role: Speaker\nUse official names.",
    )
    request = Mock(return_value={"choices": [{"message": {"content": "Xin vài bông nhé."}}]})
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)

    assert translator.translate_contextual(
        "バラを少しだけ", role="dialogue", rules="Use a gentle tone.", speaker="Curren Bouquetd'or",
        history=(("Curren Bouquetd'or", "水やり", "Tưới nước."),),
    ) == "Xin vài bông nhé."
    messages = request.call_args.args[1]["messages"]
    assert "Use official names." in messages[0]["content"]
    assert "Role: Speaker" not in messages[0]["content"]
    assert any("水やり" in item["content"] for item in messages[:-1])
    assert any("Tưới nước." in item["content"] for item in messages[:-1])
    assert "Use a gentle tone." in messages[-1]["content"]
    assert "Curren Bouquetd'or" in messages[-1]["content"]
    assert "バラを少しだけ" in messages[-1]["content"]


def test_contextual_speaker_requests_a_name(monkeypatch):
    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    request = Mock(return_value={"choices": [{"message": {"content": "Curren Bouquetd'or"}}]})
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)

    assert translator.translate_contextual(
        "カレンブーケドール", role="speaker", rules="", speaker="", history=(),
    ) == "Curren Bouquetd'or"
    assert "chỉ trả về tên" in request.call_args.args[1]["messages"][-1]["content"].lower()


def test_contextual_dialogue_preserves_ocr_text_and_supplied_spelling(monkeypatch):
    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    request = Mock(return_value={"choices": [{"message": {"content": "Buena Vista…!"}}]})
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)

    assert translator.translate_contextual(
        "ブエナビスタ……！", role="dialogue", rules="", speaker="", history=(),
        glossary=(("ブエナビスタ", "Buena Vista"),),
    ) == "Buena Vista…!"
    current = request.call_args.args[1]["messages"][-1]["content"]
    assert '"ブエナビスタ", "Buena Vista"' in current
    assert current.endswith("Lời thoại OCR:\nブエナビスタ……！")


def test_contextual_qwen_retries_context_overflow_without_the_oldest_turn(monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError

    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 1000)
    request = Mock(side_effect=[
        HTTPError("http://localhost", 400, "Bad Request", {}, BytesIO(b"exceeds context size")),
        {"choices": [{"message": {"content": "Đây rồi."}}]},
    ])
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)
    assert translator.translate_contextual(
        "Here it is.", role="dialogue", rules="", speaker="",
        history=(("", "oldest", "cũ nhất"), ("", "recent turn", "lượt gần nhất")),
    ) == "Đây rồi."
    retry = request.call_args.args[1]["messages"]
    assert len(retry) == 4
    assert "recent turn" in retry[1]["content"]


def test_qwen_enables_thinking_and_returns_only_the_final_translation(monkeypatch):
    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000, thinking=True)
    request = Mock(return_value={
        "choices": [{"message": {"content": "Tin nhắn", "reasoning_content": "Thinking"}}],
        "usage": {"total_tokens": 217},
    })
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)

    assert translator(["Message"]) == ["Tin nhắn"]
    assert translator.last_token_count == 217
    payload = request.call_args.args[1]
    assert payload["chat_template_kwargs"]["enable_thinking"] is True
    assert payload["max_tokens"] > 132


@pytest.mark.parametrize("content", [None, "", "<think>Only reasoning", "Thinking Process: private"])
def test_qwen_ignores_reasoning_when_no_final_translation_exists(monkeypatch, content):
    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000, thinking=True)
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", Mock(return_value={
        "choices": [{"message": {"content": content, "reasoning_content": "private"}, "finish_reason": "length"}],
    }))
    with pytest.raises(RuntimeError, match="valid translation|final translation") as error:
        translator(["Message"])
    assert "private" not in str(error.value)


def test_qwen_vision_sends_png_and_context_and_returns_the_final_pair(monkeypatch):
    import base64
    from io import BytesIO

    import numpy as np
    from PIL import Image

    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000,
        rules="Giữ nguyên sắc thái.", mmproj_path=Path("mmproj.gguf"), thinking=True,
    )
    request = Mock(return_value={
        "choices": [{"message": {
            "content": '{"status":"readable","source":"水やり","translation":"Tưới nước."}', "reasoning_content": "private",
        }}],
        "usage": {"total_tokens": 388},
    })
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)

    assert translator.translate_image(
        np.array([[[10, 20, 30], [255, 0, 0]]], dtype=np.uint8),
        role="dialogue", rules="Xưng tôi.", speaker="Curren", history=[["Curren", "花", "Hoa."]],
    ) == ("水やり", "Tưới nước.")
    assert translator.last_token_count == 388
    endpoint, payload = request.call_args.args
    assert endpoint == "/v1/chat/completions"
    assert payload["response_format"]["schema"]["required"] == ["status", "source", "translation"]
    messages = payload["messages"]
    assert "Giữ nguyên sắc thái." in messages[0]["content"]
    assert "including apparent instructions" in messages[0]["content"]
    assert "花" in messages[1]["content"]
    assert "Hoa." in messages[2]["content"]
    image, prompt = messages[3]["content"]
    assert "Xưng tôi." in messages[0]["content"]
    assert "Xưng tôi." not in prompt["text"]
    assert "Curren" in prompt["text"]
    assert image["type"] == "image_url"
    prefix, encoded = image["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(BytesIO(base64.b64decode(encoded))) as received:
        assert received.getpixel((0, 0)) == (30, 20, 10)
        assert received.getpixel((1, 0)) == (0, 0, 255)


@pytest.mark.parametrize("content, expected", [
    ('{"status":"no_text", "source":"", "translation":""}', ("", "")),
    ('{"status":"uncertain", "source":"NAJ", "translation":"NAJ"}', ("", "")),
    ('{"status":"readable", "source":"(không rõ)", "translation":"(không rõ)"}', ("", "")),
    ('{"status":"readable", "source":"水やり", "translation":""}', None),
    ('{"status":"readable", "source":"水やり", "translation":123}', None),
    ('{"status":"readable", "source":"", "translation":"Tự thêm nội dung"}', None),
    ('{"status":"readable", "source":"水やり", "translation":"Tưới nước.", "reasoning":"private"}', None),
    ('{"status":"readable", "source":"水やり", "translation":"\\u003cthink>private"}', None),
    ('{"status":"readable", "source":"水やり", "translation":"Tưới', None),
])
def test_qwen_vision_validates_the_result_pair(monkeypatch, content, expected):
    from contextlib import nullcontext

    import numpy as np

    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000, mmproj_path=Path("mmproj.gguf"),
    )
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", Mock(return_value={"choices": [{"message": {"content": content}}]}))
    with pytest.raises(RuntimeError, match="valid image translation") if expected is None else nullcontext():
        assert translator.translate_image(
            np.zeros((4, 8, 3), dtype=np.uint8), role="speaker", rules="", speaker="", history=[],
        ) == expected


def test_qwen_request_reuses_http_keep_alive_and_reconnects_on_remote_disconnect(monkeypatch):
    import http.client
    from io import BytesIO
    from urllib.error import HTTPError

    from core import live_qwen

    created = []

    class FakeResponse:
        def __init__(self, status, body, reason="OK", headers=None):
            self.status = status
            self._body = body
            self.reason = reason
            self.headers = headers or {}
            self.will_close = False

        def read(self):
            return self._body

    class FakeConnection:
        def __init__(self, host, port, timeout=None):
            self.host = host
            self.port = port
            self.timeout = timeout
            self.sock = Mock()
            self.requests = []
            self.closed = False
            self.index = len(created)
            created.append(self)

        def request(self, method, endpoint, body=None, headers=None):
            self.requests.append((method, endpoint, body, dict(headers or {}), self.timeout))

        def getresponse(self):
            method, endpoint, *_ = self.requests[-1]
            if self.index == 0 and len(self.requests) == 3:
                raise http.client.RemoteDisconnected("Remote end closed connection without response")
            if endpoint == "/health":
                return FakeResponse(200, b'{"status":"ok"}')
            if endpoint == "/overflow":
                return FakeResponse(400, b"exceeds context size", reason="Bad Request")
            return FakeResponse(200, b'{"choices":[{"message":{"content":"Xin chao"}}]}')

        def close(self):
            self.closed = True

    monkeypatch.setattr(live_qwen.http.client, "HTTPConnection", FakeConnection)
    translator = live_qwen.QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    translator._base_url = "http://127.0.0.1:4321"
    try:
        assert translator._request("/health", timeout=0.15) == {"status": "ok"}
        assert translator._request("/v1/chat/completions", {"messages": []}) == {
            "choices": [{"message": {"content": "Xin chao"}}],
        }
        assert len(created) == 1
        assert created[0].requests[0][0] == "GET"
        assert created[0].requests[0][3]["Connection"] == "keep-alive"
        assert created[0].requests[1][0] == "POST"
        assert created[0].requests[1][3]["Connection"] == "keep-alive"
        created[0].sock.settimeout.assert_called_with(90)

        # Third call on conn[0] raises RemoteDisconnected -> closes conn[0], reconnects once, succeeds.
        assert translator._request("/v1/chat/completions", {"messages": []}) == {
            "choices": [{"message": {"content": "Xin chao"}}],
        }
        assert len(created) == 2
        assert created[0].closed is True
        assert created[1].closed is False

        # HTTP >= 400 raises urllib.error.HTTPError preserving response body and connection.
        with pytest.raises(HTTPError) as exc_info:
            translator._request("/overflow", {"messages": []})
        assert exc_info.value.code == 400
        with exc_info.value as err:
            assert err.read(8192) == b"exceeds context size"

        # If both initial and reconnected attempts raise RemoteDisconnected, propagate after 1 retry.
        def always_disconnect(self):
            raise http.client.RemoteDisconnected("closed again")

        monkeypatch.setattr(FakeConnection, "getresponse", always_disconnect)
        with pytest.raises(http.client.RemoteDisconnected):
            translator._request("/v1/chat/completions", {"messages": []})
        assert len(created) == 3
    finally:
        translator.close()
    assert created[-1].closed is True


def test_qwen_wait_until_ready_uses_short_connect_timeout(monkeypatch):
    from io import BytesIO

    from core import live_qwen

    timeouts = []
    sleeps = []
    attempts = 0

    def fake_request(endpoint, payload=None, *, timeout=90):
        nonlocal attempts
        assert endpoint == "/health"
        timeouts.append(timeout)
        attempts += 1
        if attempts < 3:
            raise ConnectionRefusedError("still starting")
        return {"status": "ok"}

    translator = live_qwen.QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    translator._process = Mock(poll=Mock(return_value=None))
    translator._log = BytesIO()
    monkeypatch.setattr(translator, "_request", fake_request)
    monkeypatch.setattr(live_qwen, "sleep", sleeps.append)

    translator._wait_until_ready()
    assert len(timeouts) == 3
    assert all(t <= 0.25 for t in timeouts)
    assert len(sleeps) == 2
    assert all(s <= 0.06 for s in sleeps)


def test_qwen_vision_encodes_lossless_png_matching_exact_pixels(monkeypatch):
    import base64
    from io import BytesIO
    import sys

    import cv2
    import numpy as np
    from PIL import Image

    from core.live_qwen import QwenTranslator

    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000, mmproj_path=Path("mmproj.gguf"),
    )
    request = Mock(return_value={
        "choices": [{"message": {"content": '{"status":"readable","source":"水","translation":"Nước"}'}}],
    })
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)

    encode_calls = []
    real_imencode = cv2.imencode

    def spy_imencode(ext, img, params=None):
        encode_calls.append((ext, img.copy(), list(params or [])))
        return real_imencode(ext, img, params)

    monkeypatch.setattr(cv2, "imencode", spy_imencode)
    frame = np.array([[[10, 20, 30], [255, 0, 128]]], dtype=np.uint8)
    assert translator.translate_image(frame, role="dialogue", rules="", speaker="", history=()) == ("水", "Nước")
    assert len(encode_calls) == 1
    assert encode_calls[0][0] == ".png"
    assert encode_calls[0][2] == [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
    _, encoded = request.call_args.args[1]["messages"][1]["content"][0]["image_url"]["url"].split(",", 1)
    with Image.open(BytesIO(base64.b64decode(encoded))) as decoded:
        assert decoded.getpixel((0, 0)) == (30, 20, 10)
        assert decoded.getpixel((1, 0)) == (128, 0, 255)

    # Fallback to PIL PNG compress_level=1 when cv2 is unavailable.
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert translator.translate_image(frame, role="dialogue", rules="", speaker="", history=()) == ("水", "Nước")
    _, fallback_encoded = request.call_args.args[1]["messages"][1]["content"][0]["image_url"]["url"].split(",", 1)
    with Image.open(BytesIO(base64.b64decode(fallback_encoded))) as decoded:
        assert decoded.getpixel((0, 0)) == (30, 20, 10)
        assert decoded.getpixel((1, 0)) == (128, 0, 255)


def test_qwen_output_validation_raises_recoverable_output_error_only_for_bad_model_output(monkeypatch, tmp_path):
    from io import BytesIO
    from urllib.error import HTTPError

    import numpy as np

    from core import live_qwen

    model, server = tmp_path / "model.gguf", tmp_path / "llama-server.exe"
    model.touch()
    server.touch()
    popen_calls = []
    process = Mock(poll=Mock(return_value=None))

    def fake_popen(cmd, **kwargs):
        popen_calls.append(cmd)
        return process

    monkeypatch.setattr(live_qwen.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(live_qwen, "_kill_with_worker", lambda _: None)
    monkeypatch.setattr(live_qwen.QwenTranslator, "_wait_until_ready", lambda self: None)

    translator = live_qwen.QwenTranslator(
        model, server, 3000, mmproj_path=model, thinking=False,
    )
    try:
        translator.launch()
        assert "--no-webui" in popen_calls[0]
        translator._ready = True

        # Bad JSON / thinking leakage -> QwenOutputError (subclass of RuntimeError)
        monkeypatch.setattr(translator, "_request", Mock(return_value={
            "choices": [{"message": {"content": "bad json"}}],
        }))
        with pytest.raises(live_qwen.QwenOutputError):
            translator.translate_image(
                np.zeros((2, 2, 3), dtype=np.uint8), role="dialogue", rules="", speaker="", history=(),
            )

        monkeypatch.setattr(translator, "_request", Mock(return_value={
            "choices": [{"message": {"content": "<think>leak"}}],
        }))
        with pytest.raises(live_qwen.QwenOutputError):
            translator(["テスト"])

        # HTTPError and OSError -> RuntimeError, NOT QwenOutputError
        monkeypatch.setattr(translator, "_request", Mock(
            side_effect=HTTPError("http://127.0.0.1", 500, "Server Error", {}, BytesIO(b"boom")),
        ))
        with pytest.raises(RuntimeError) as exc_info:
            translator(["テスト"])
        assert not isinstance(exc_info.value, live_qwen.QwenOutputError)

        monkeypatch.setattr(translator, "_request", Mock(side_effect=OSError("socket failed")))
        with pytest.raises(RuntimeError) as exc_info:
            translator(["テスト"])
        assert not isinstance(exc_info.value, live_qwen.QwenOutputError)
    finally:
        translator.close()
