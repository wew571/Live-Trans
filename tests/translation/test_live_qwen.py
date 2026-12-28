from pathlib import Path
from unittest.mock import Mock

import pytest


def test_prelaunched_qwen_waits_for_readiness_before_first_translation(tmp_path, monkeypatch):
    from core.translation import live_qwen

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
    from core.translation.live_qwen import QwenTranslator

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
    from core.translation.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    request = Mock(return_value={"choices": [{"message": {"content": "Tiếp tục"}}]})
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)
    translator(["Continue"])
    prompt = request.call_args.args[1]["messages"][0]["content"]
    assert prompt.splitlines() == [
        "Dịch lời thoại tiếng Nhật hoặc tiếng Anh sang phụ đề tiếng Việt tự nhiên, sát ý.",
        "Đầu vào là tên người nói nếu biết và các dòng văn bản thuộc một lượt thoại. Đọc các dòng như một đoạn liên tục.",
        "Chỉ trả về bản dịch của lời thoại, bỏ nhãn tên người nói. Giữ sắc thái, ngập ngừng và dấu ngoặc độc thoại nếu có.",
        "Không tự thêm chủ ngữ, sự kiện hay lời giải thích khi bản gốc mơ hồ.",
    ]


def test_qwen_rejects_thinking_in_the_response(monkeypatch):
    from core.translation.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", Mock(return_value={
        "choices": [{"message": {"content": "Tin nhắn", "reasoning_content": "Thinking"}}],
    }))
    with pytest.raises(RuntimeError, match="thinking"):
        translator(["Message"])


def test_long_ocr_gets_more_output_tokens_and_rejects_a_truncated_translation(monkeypatch):
    from core.translation.live_qwen import QwenOutputError, QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    request = Mock(return_value={
        "choices": [{"message": {"content": "Bản dịch còn thiếu"}, "finish_reason": "length"}],
    })
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)
    with pytest.raises(QwenOutputError, match="truncated"):
        translator(["Dialogue from OCR. " * 15])
    assert request.call_args.args[1]["max_tokens"] > 132

def test_contextual_qwen_uses_recent_dialogue_and_current_crop_rules(monkeypatch):
    from core.translation.live_qwen import QwenTranslator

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
    from core.translation.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    request = Mock(return_value={"choices": [{"message": {"content": "Curren Bouquetd'or"}}]})
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)

    assert translator.translate_contextual(
        "カレンブーケドール", role="speaker", rules="", speaker="", history=(),
    ) == "Curren Bouquetd'or"
    assert "chỉ trả về tên" in request.call_args.args[1]["messages"][-1]["content"].lower()


def test_contextual_dialogue_preserves_ocr_text_and_supplied_spelling(monkeypatch):
    from core.translation.live_qwen import QwenTranslator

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
    assert current.endswith("Lời thoại:\nブエナビスタ……！")


def test_contextual_qwen_retries_context_overflow_without_the_oldest_turn(monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError

    from core.translation.live_qwen import QwenTranslator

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
    from core.translation.live_qwen import QwenTranslator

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
    from core.translation.live_qwen import QwenTranslator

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

    from core.translation.live_qwen import QwenTranslator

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
    assert "Xưng tôi." not in messages[0]["content"]
    assert "Xưng tôi." in prompt["text"]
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

    from core.translation.live_qwen import QwenTranslator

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

    from core.translation import live_qwen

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

    from core.translation import live_qwen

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

    from core.translation.live_qwen import QwenTranslator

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

    from core.translation import live_qwen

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


def _sse_response_bytes(chunks: list[dict | str], *, chunked: bool = True) -> bytes:
    import json

    events = []
    for item in chunks:
        payload = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        raw = f"data: {payload}\n\n".encode("utf-8")
        if chunked:
            events.append(f"{len(raw):x}\r\n".encode("ascii") + raw + b"\r\n")
        else:
            events.append(raw)
    if chunked:
        events.append(b"0\r\n\r\n")
    return b"".join(events)


def test_qwen_sse_streaming_emits_incremental_deltas_and_records_usage(monkeypatch):
    import json
    import socket
    import threading

    from core.translation.live_qwen import QwenTranslator

    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    captured_payloads = []

    def serve():
        conn, _ = server.accept()
        with conn:
            buf = b""
            while b"\r\n\r\n" not in buf:
                buf += conn.recv(4096)
            head, body = buf.split(b"\r\n\r\n", 1)
            length = 0
            for line in head.decode("ascii").split("\r\n"):
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1].strip())
            while len(body) < length:
                body += conn.recv(4096)
            captured_payloads.append(json.loads(body[:length].decode("utf-8")))
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
            )
            sse = _sse_response_bytes([
                {"choices": [{"index": 0, "delta": {"content": "Chào "}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": "buổi "}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": "sáng."}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"total_tokens": 145}},
                "[DONE]",
            ])
            conn.sendall(sse)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    translator._base_url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(translator, "_start", Mock())
    deltas = []
    try:
        result = translator.translate_contextual(
            "おはよう", role="dialogue", rules="", speaker="Alice", history=(), on_delta=deltas.append,
        )
        thread.join(timeout=2)
    finally:
        translator.close()
        server.close()

    assert result == "Chào buổi sáng."
    assert deltas == ["Chào", "Chào buổi", "Chào buổi sáng."]
    assert translator.last_token_count == 145
    assert captured_payloads[0]["stream"] is True
    assert captured_payloads[0]["stream_options"] == {"include_usage": True}


def test_qwen_sse_non_contextual_batch_streams_with_index_and_cancels(monkeypatch):
    import json
    import socket
    from threading import Event, Thread

    from core.translation.live_qwen import QwenCancelledError, QwenTranslator

    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]

    def serve():
        conn, _ = server.accept()
        with conn:
            for item in (
                [
                    {"choices": [{"delta": {"content": "M"}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "ột"}, "finish_reason": "stop"}], "usage": {"total_tokens": 41}},
                    "[DONE]",
                ],
                [
                    {"choices": [{"delta": {"content": "Ha"}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "i"}, "finish_reason": "stop"}], "usage": {"total_tokens": 42}},
                    "[DONE]",
                ],
            ):
                buf = b""
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(4096)
                    if not chunk:
                        return
                    buf += chunk
                head, body = buf.split(b"\r\n\r\n", 1)
                length = 0
                for line in head.decode("ascii").split("\r\n"):
                    if line.lower().startswith("content-length:"):
                        length = int(line.split(":", 1)[1].strip())
                while len(body) < length:
                    body += conn.recv(4096)
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
                )
                conn.sendall(_sse_response_bytes(item))

    thread = Thread(target=serve, daemon=True)
    thread.start()

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    translator._base_url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(translator, "_start", Mock())
    deltas = []
    try:
        assert translator(["One", "", "Two"], on_delta=lambda i, text: deltas.append((i, text))) == ["Một", "", "Hai"]
        thread.join(timeout=2)
        assert deltas == [(0, "M"), (0, "Một"), (2, "Ha"), (2, "Hai")]
        assert translator.last_token_count == 42

        cancel_event = Event()
        cancel_event.set()
        with pytest.raises(QwenCancelledError):
            translator(["One"], cancel_event=cancel_event)
    finally:
        translator.close()
        server.close()

    server2 = socket.create_server(("127.0.0.1", 0))
    port2 = server2.getsockname()[1]

    def serve_once():
        conn, _ = server2.accept()
        with conn:
            buf = b""
            while b"\r\n\r\n" not in buf:
                buf += conn.recv(4096)
            head, body = buf.split(b"\r\n\r\n", 1)
            length = 0
            for line in head.decode("ascii").split("\r\n"):
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1].strip())
            while len(body) < length:
                body += conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
            )
            conn.sendall(_sse_response_bytes([
                {"choices": [{"delta": {"content": json.loads(body[:length])["messages"][-1]["content"][-3:]}, "finish_reason": "stop"}]},
                "[DONE]",
            ]))

    t2 = Thread(target=serve_once, daemon=True)
    t2.start()
    translator2 = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    translator2._base_url = f"http://127.0.0.1:{port2}"
    monkeypatch.setattr(translator2, "_start", Mock())
    mid_cancel = Event()
    batch_deltas = []

    def stop_after_first(idx, text):
        batch_deltas.append((idx, text))
        mid_cancel.set()

    try:
        with pytest.raises(QwenCancelledError):
            translator2(["One", "Two"], on_delta=stop_after_first, cancel_event=mid_cancel)
        t2.join(timeout=2)
        assert [idx for idx, _ in batch_deltas] == [0]
    finally:
        translator2.close()
        server2.close()


def test_qwen_sse_never_streams_reasoning_or_think_tags(monkeypatch):
    from core.translation import live_qwen
    from core.translation.live_qwen import QwenOutputError, QwenTranslator

    def run_stream(chunks, *, thinking):
        body_bytes = _sse_response_bytes(chunks, chunked=False)

        class FakeStreamResponse:
            status = 200
            reason = "OK"
            headers = {}
            will_close = True
            chunked = False
            length = None

            def __init__(self):
                self._lines = body_bytes.splitlines(keepends=True)
                self._pos = 0

            def readline(self):
                if self._pos >= len(self._lines):
                    return b""
                line = self._lines[self._pos]
                self._pos += 1
                return line

            def read(self):
                return b""

        class FakeConn:
            def __init__(self, *a, **kw):
                self.sock = Mock()

            def request(self, *a, **kw):
                pass

            def getresponse(self):
                return FakeStreamResponse()

            def close(self):
                pass

        monkeypatch.setattr(live_qwen.http.client, "HTTPConnection", FakeConn)
        translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000, thinking=thinking)
        translator._base_url = "http://127.0.0.1:4321"
        monkeypatch.setattr(translator, "_start", Mock())
        deltas = []
        try:
            res = translator.translate_contextual(
                "Hello", role="dialogue", rules="", speaker="", history=(), on_delta=deltas.append,
            )
            return res, deltas
        finally:
            translator.close()

    # 1) Thinking enabled: reasoning_content never emitted; only final answer streamed.
    res, deltas = run_stream([
        {"choices": [{"delta": {"reasoning_content": "secret chain "}, "finish_reason": None}]},
        {"choices": [{"delta": {"reasoning_content": "of thought"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "Xin "}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "chào."}, "finish_reason": "stop"}]},
        "[DONE]",
    ], thinking=True)
    assert res == "Xin chào."
    assert deltas == ["Xin", "Xin chào."]
    assert all("secret" not in d and "thought" not in d for d in deltas)

    # 2) Thinking disabled + reasoning_content -> nothing emitted, raises QwenOutputError.
    deltas_disabled = []
    with pytest.raises(QwenOutputError):
        body_bytes = _sse_response_bytes([
            {"choices": [{"delta": {"reasoning_content": "secret"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "Xin chào"}, "finish_reason": "stop"}]},
            "[DONE]",
        ], chunked=False)

        class FakeResp2:
            status = 200
            reason = "OK"
            headers = {}
            will_close = True
            chunked = False
            length = None

            def __init__(self):
                self._lines = body_bytes.splitlines(keepends=True)
                self._pos = 0

            def readline(self):
                if self._pos >= len(self._lines):
                    return b""
                line = self._lines[self._pos]
                self._pos += 1
                return line

            def read(self):
                return b""

        class FakeConn2:
            def __init__(self, *a, **kw):
                self.sock = Mock()

            def request(self, *a, **kw):
                pass

            def getresponse(self):
                return FakeResp2()

            def close(self):
                pass

        monkeypatch.setattr(live_qwen.http.client, "HTTPConnection", FakeConn2)
        t = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000, thinking=False)
        t._base_url = "http://127.0.0.1:4321"
        monkeypatch.setattr(t, "_start", Mock())
        try:
            t.translate_contextual("Hello", role="dialogue", rules="", speaker="", history=(), on_delta=deltas_disabled.append)
        finally:
            t.close()
    assert deltas_disabled == []

    # 3) Split <think> tag and "Thinking Process:" in content -> never flash partial tags!
    for bad_chunks in (
        [
            {"choices": [{"delta": {"content": "<"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "think>"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "private</think>Xin chào"}, "finish_reason": "stop"}]},
            "[DONE]",
        ],
        [
            {"choices": [{"delta": {"content": "Thinking"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": " Process: private"}, "finish_reason": "stop"}]},
            "[DONE]",
        ],
        [
            {"choices": [{"delta": {"content": "Thi"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "nking Process: private"}, "finish_reason": "stop"}]},
            "[DONE]",
        ],
    ):
        bad_bytes = _sse_response_bytes(bad_chunks, chunked=False)

        class FakeResp3:
            status = 200
            reason = "OK"
            headers = {}
            will_close = True
            chunked = False
            length = None

            def __init__(self):
                self._lines = bad_bytes.splitlines(keepends=True)
                self._pos = 0

            def readline(self):
                if self._pos >= len(self._lines):
                    return b""
                line = self._lines[self._pos]
                self._pos += 1
                return line

            def read(self):
                return b""

        class FakeConn3:
            def __init__(self, *a, **kw):
                self.sock = Mock()

            def request(self, *a, **kw):
                pass

            def getresponse(self):
                return FakeResp3()

            def close(self):
                pass

        monkeypatch.setattr(live_qwen.http.client, "HTTPConnection", FakeConn3)
        t = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000, thinking=False)
        t._base_url = "http://127.0.0.1:4321"
        monkeypatch.setattr(t, "_start", Mock())
        bad_deltas = []
        try:
            with pytest.raises(QwenOutputError):
                t.translate_contextual("Hello", role="dialogue", rules="", speaker="", history=(), on_delta=bad_deltas.append)
        finally:
            t.close()
        assert bad_deltas == []


def test_qwen_vision_sse_emits_source_early_and_suppresses_no_text_partials(monkeypatch):
    from threading import Event
    import numpy as np

    from core.translation import live_qwen
    from core.translation.live_qwen import QwenCancelledError, QwenOutputError, QwenTranslator

    def make_fake_http(chunks):
        body_bytes = _sse_response_bytes(chunks, chunked=False)

        class FakeResp:
            status = 200
            reason = "OK"
            headers = {}
            will_close = True
            chunked = False
            length = None

            def __init__(self):
                self._lines = body_bytes.splitlines(keepends=True)
                self._pos = 0

            def readline(self):
                if self._pos >= len(self._lines):
                    return b""
                line = self._lines[self._pos]
                self._pos += 1
                return line

            def read(self):
                return b""

        class FakeConn:
            def __init__(self, *a, **kw):
                self.sock = Mock()

            def request(self, *a, **kw):
                pass

            def getresponse(self):
                return FakeResp()

            def close(self):
                pass

        monkeypatch.setattr(live_qwen.http.client, "HTTPConnection", FakeConn)

    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    # 1) Escapes + split \uXXXX + early on_source before translation completes.
    make_fake_http([
        {"choices": [{"delta": {"content": '{"status":"readable","source":"Say \\"Hi\\"\\n'}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": '\\u6c34","translation":"N'}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": 'ói \\"Chào\\"\\'}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": 'n\\u01'}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": 'b0\\u1edbc"}'}, "finish_reason": "stop"}], "usage": {"total_tokens": 99}},
        "[DONE]",
    ])
    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000, mmproj_path=Path("mmproj.gguf"))
    translator._base_url = "http://127.0.0.1:4321"
    monkeypatch.setattr(translator, "_start", Mock())
    events = []
    try:
        src, tr = translator.translate_image(
            frame, role="dialogue", rules="", speaker="", history=(),
            on_source=lambda s: events.append(("source", s)),
            on_delta=lambda d: events.append(("delta", d)),
        )
    finally:
        translator.close()

    assert (src, tr) == ('Say "Hi"\n水', 'Nói "Chào"\nước')
    assert translator.last_token_count == 99
    assert events[0] == ("source", 'Say "Hi"\n水')
    assert sum(1 for kind, _ in events if kind == "source") == 1
    assert [val for kind, val in events if kind == "delta"] == [
        "N", 'Nói "Chào"', 'Nói "Chào"\nước',
    ]

    # 2) on_source sets cancel_event -> raises QwenCancelledError immediately without emitting translation.
    make_fake_http([
        {"choices": [{"delta": {"content": '{"status":"readable","source":"おはよう","trans'}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": 'lation":"Chào buổi sáng."}'}, "finish_reason": "stop"}]},
        "[DONE]",
    ])
    cancel_ev = Event()
    sources = []
    deltas = []

    def on_src_cancel(s):
        sources.append(s)
        cancel_ev.set()

    with pytest.raises(QwenCancelledError):
        translator.translate_image(
            frame, role="dialogue", rules="", speaker="", history=(),
            on_source=on_src_cancel, on_delta=deltas.append, cancel_event=cancel_ev,
        )
    assert sources == ["おはよう"]
    assert deltas == []

    # 3) no_text and uncertain NEVER flash partial text to on_delta or non-empty text to on_source,
    # even when "status" arrives AFTER "source" and "translation".
    for payload in (
        '{"status":"no_text","source":"","translation":""}',
        '{"status":"uncertain","source":"NAJ","translation":"NAJ"}',
        '{"source":"NAJ","translation":"NAJ","status":"uncertain"}',
        '{"source":"Junk","translation":"Rác","status":"no_text"}',
    ):
        make_fake_http([
            {"choices": [{"delta": {"content": payload[:22]}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": payload[22:]}, "finish_reason": "stop"}]},
            "[DONE]",
        ])
        s_list, d_list = [], []
        assert translator.translate_image(
            frame, role="dialogue", rules="", speaker="", history=(),
            on_source=s_list.append, on_delta=d_list.append,
        ) == ("", "")
        assert s_list == []
        assert d_list == []

    # 3b) When "status":"readable" arrives after "source"/"translation", emission waits until status closes.
    make_fake_http([
        {"choices": [{"delta": {"content": '{"source":"水","translation":"Nư'}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": 'ớc","status":"read'}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": 'able"}'}, "finish_reason": "stop"}]},
        "[DONE]",
    ])
    s_late, d_late = [], []
    assert translator.translate_image(
        frame, role="dialogue", rules="", speaker="", history=(),
        on_source=s_late.append, on_delta=d_late.append,
    ) == ("水", "Nước")
    assert s_late == ["水"]
    assert d_late == ["Nước"]

    # 4) Escaped <think> inside Vision translation never flashes to on_delta and raises QwenOutputError.
    make_fake_http([
        {"choices": [{"delta": {"content": '{"status":"readable","source":"水","translation":"\\u003cthink'}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": '>secret"}'}, "finish_reason": "stop"}]},
        "[DONE]",
    ])
    d_list = []
    with pytest.raises(QwenOutputError):
        translator.translate_image(
            frame, role="dialogue", rules="", speaker="", history=(), on_delta=d_list.append,
        )
    assert d_list == []

    # 5) Direct unit checks on _extract_vision_stream_fields for incomplete escapes & surrogate pairs.
    from core.translation.live_qwen import _extract_vision_stream_fields
    assert _extract_vision_stream_fields('{"status":"readable","source":"A","translation":"Hi\\uD83D') == ("readable", "A", "Hi")
    assert _extract_vision_stream_fields('{"status":"readable","source":"A","translation":"Hi\\uD83D\\uDE00') == ("readable", "A", "Hi😀")
    assert _extract_vision_stream_fields('{"status":"readable","source":"A') == ("readable", None, None)


def test_qwen_cancel_closes_active_http_connection_and_keeps_server_alive(tmp_path):
    import socket
    from threading import Event, Thread
    from time import perf_counter

    from core.translation.live_qwen import QwenCancelledError, QwenTranslator

    model, server_bin = tmp_path / "m.gguf", tmp_path / "llama-server.exe"
    model.touch()
    server_bin.touch()

    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    accepted = []

    def serve():
        c1, _ = server.accept()
        accepted.append(c1)
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += c1.recv(4096)
        head, body = buf.split(b"\r\n\r\n", 1)
        length = int(next(l.split(":", 1)[1] for l in head.decode().split("\r\n") if l.lower().startswith("content-length:")))
        while len(body) < length:
            body += c1.recv(4096)
        c1.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
        )
        first = 'data: {"choices":[{"delta":{"content":"Đang"},"finish_reason":null}]}\n\n'.encode("utf-8")
        c1.sendall(f"{len(first):x}\r\n".encode("ascii") + first + b"\r\n")

        c2, _ = server.accept()
        accepted.append(c2)
        buf2 = b""
        while b"\r\n\r\n" not in buf2:
            buf2 += c2.recv(4096)
        head2, body2 = buf2.split(b"\r\n\r\n", 1)
        length2 = int(next(l.split(":", 1)[1] for l in head2.decode().split("\r\n") if l.lower().startswith("content-length:")))
        while len(body2) < length2:
            body2 += c2.recv(4096)
        c2.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
        )
        c2.sendall(_sse_response_bytes([
            {"choices": [{"delta": {"content": "Xong rồi."}, "finish_reason": "stop"}]},
            "[DONE]",
        ]))
        c1.close()
        c2.close()

    thread = Thread(target=serve, daemon=True)
    thread.start()

    process = Mock()
    process.poll.return_value = None
    translator = QwenTranslator(model, server_bin, 3000)
    translator._base_url = f"http://127.0.0.1:{port}"
    translator._process = process
    translator._ready = True

    first_delta = Event()
    cancel_t0 = []

    def on_first(partial):
        if partial == "Đang":
            first_delta.set()

    def trigger_cancel():
        assert first_delta.wait(timeout=2)
        cancel_t0.append(perf_counter())
        translator.cancel()

    canceller = Thread(target=trigger_cancel, daemon=True)
    canceller.start()
    try:
        with pytest.raises(QwenCancelledError):
            translator.translate_contextual(
                "Waiting", role="dialogue", rules="", speaker="", history=(), on_delta=on_first,
            )
        elapsed_ms = (perf_counter() - cancel_t0[0]) * 1000
        assert elapsed_ms < 200
        assert translator._process is process
        assert translator._ready is True
        process.kill.assert_not_called()

        assert translator.translate_contextual(
            "Next", role="dialogue", rules="", speaker="", history=(), on_delta=lambda _: None,
        ) == "Xong rồi."
        thread.join(timeout=2)
        assert len(accepted) == 2
    finally:
        translator._process = None
        translator.close()
        server.close()


def test_qwen_watermark_kv_history_preserves_prefix_across_turns_and_resets_on_clear(monkeypatch):
    import numpy as np

    from core.translation.live_qwen import _KV_WATERMARK_SLACK, QwenTranslator
    from core.live.live_text_processing import normalize_live_text

    assert _KV_WATERMARK_SLACK == 4
    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000, mmproj_path=Path("mmproj.gguf"),
    )
    sent_histories = []

    def fake_request(endpoint, payload=None, *, timeout=90):
        messages = payload["messages"]
        turn_pairs = (len(messages) - 2) // 2
        turns = tuple(
            messages[1 + 2 * i]["content"].splitlines()[-1]
            for i in range(turn_pairs)
        )
        sent_histories.append(turns)
        content = messages[-1]["content"]
        if isinstance(content, list):
            idx = len(sent_histories)
            return {"choices": [{"message": {"content": f'{{"status":"readable","source":"水\\u3000やり{idx}","translation":"Tưới {idx}."}}'}}]}
        return {"choices": [{"message": {"content": f"tr-{len(sent_histories)}"}}]}

    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", fake_request)

    # 1) history_turns=2 over 8 turns: prefix grows up to 2 + 4 = 6, then evicts back to 2 on turn 8.
    all_turns = [("sp", f"s{i}", f"tr-{i + 1}") for i in range(8)]
    window = ()
    for i in range(8):
        translator.translate_contextual(f"s{i}", role="dialogue", rules="", speaker="sp", history=window)
        window = (*window, all_turns[i])[-2:]

    assert [len(h) for h in sent_histories] == [0, 1, 2, 3, 4, 5, 6, 2]
    assert sent_histories[6] == ("s0", "s1", "s2", "s3", "s4", "s5")
    assert sent_histories[7] == ("s5", "s6")

    # Speaker crop then dialogue crop on turn 9 share the exact same KV prefix (extension then suffix hit).
    sent_histories.clear()
    translator.translate_contextual("Name", role="speaker", rules="", speaker="", history=window)
    translator.translate_contextual("s8", role="dialogue", rules="", speaker="sp", history=window)
    assert sent_histories == [("s5", "s6", "s7"), ("s5", "s6", "s7")]

    # 2) Clear (history=()) resets KV state completely.
    sent_histories.clear()
    translator.translate_contextual("fresh", role="dialogue", rules="", speaker="sp", history=())
    assert sent_histories == [()]

    # 3) history_turns=1 over 7 turns: grows 0 -> 1 -> 2 -> 3 -> 4 -> 5 (1 + 4), then resets to 1.
    sent_histories.clear()
    prev_turn = ()
    for i in range(7):
        res = translator.translate_contextual(f"u{i}", role="dialogue", rules="", speaker="sp", history=prev_turn)
        prev_turn = (("sp", f"u{i}", res),)
    assert [len(h) for h in sent_histories] == [0, 1, 2, 3, 4, 5, 1]
    assert sent_histories[5] == ("u0", "u1", "u2", "u3", "u4")
    assert sent_histories[6] == ("u5",)

    # 4) history_turns=1 in Vision when caller normalizes source ("水\u3000やり" -> "水 やり").
    sent_histories.clear()
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    src0, tr0 = translator.translate_image(frame, role="dialogue", rules="", speaker="", history=())
    norm0 = normalize_live_text(src0, True)
    assert norm0 == "水 やり1"
    src1, tr1 = translator.translate_image(frame, role="dialogue", rules="", speaker="", history=(("", norm0, tr0),))
    norm1 = normalize_live_text(src1, True)
    assert norm1 == "水 やり2"
    translator.translate_image(frame, role="dialogue", rules="", speaker="", history=(("", norm1, tr1),))
    assert [len(h) for h in sent_histories] == [0, 1, 2]


def test_qwen_vision_places_crop_rules_in_user_message_not_system(monkeypatch):
    import numpy as np

    from core.translation.live_qwen import QwenTranslator

    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000,
        rules="Global rule.", mmproj_path=Path("mmproj.gguf"),
    )
    request = Mock(side_effect=[
        {"choices": [{"message": {"content": '{"status":"readable","source":"アリス","translation":"Alice"}'}}]},
        {"choices": [{"message": {"content": '{"status":"readable","source":"おはよう","translation":"Chào buổi sáng."}'}}]},
    ])
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    translator.translate_image(frame, role="speaker", rules="Keep official English name.", speaker="", history=())
    translator.translate_image(frame, role="dialogue", rules="Use casual tone.", speaker="Alice", history=())

    msg_speaker = request.call_args_list[0].args[1]["messages"]
    msg_dialogue = request.call_args_list[1].args[1]["messages"]

    assert msg_speaker[0]["content"] == msg_dialogue[0]["content"]
    assert "Global rule." in msg_speaker[0]["content"]
    assert "Keep official English name." not in msg_speaker[0]["content"]
    assert "Use casual tone." not in msg_dialogue[0]["content"]

    assert "Keep official English name." in msg_speaker[-1]["content"][1]["text"]
    assert "Use casual tone." in msg_dialogue[-1]["content"][1]["text"]


def test_qwen_context_overflow_trims_history_by_binary_halving(monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError

    from core.translation.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 2000)
    monkeypatch.setattr(translator, "_start", Mock())

    seen_turn_counts = []

    def fake_request(endpoint, payload=None, *, timeout=90):
        turn_count = (len(payload["messages"]) - 2) // 2
        seen_turn_counts.append(turn_count)
        if turn_count > 0:
            raise HTTPError("http://localhost", 400, "Bad Request", {}, BytesIO(b"exceeds context size"))
        return {"choices": [{"message": {"content": "Cuối cùng."}}]}

    monkeypatch.setattr(translator, "_request", fake_request)
    history = tuple(("sp", f"s{i}", f"t{i}") for i in range(16))
    assert translator.translate_contextual("Now", role="dialogue", rules="", speaker="sp", history=history) == "Cuối cùng."
    assert seen_turn_counts == [16, 8, 4, 2, 1, 0]
    assert len(seen_turn_counts) - 1 <= 5
    assert translator._kv_turns == ()

    # Also verify QwenContextLimitError binary halving directly.
    from core.translation.live_qwen import QwenContextLimitError
    attempts = []

    def complete_with_limit(messages):
        count = (len(messages) - 2) // 2
        attempts.append(count)
        if count > 4:
            raise QwenContextLimitError("too long")
        return "ok"

    prefix = [{"role": "system", "content": "sys"}]
    for i in range(16):
        prefix.extend((
            {"role": "user", "content": f"u{i}"},
            {"role": "assistant", "content": f"a{i}"},
        ))
    assert QwenTranslator._with_recent_history(prefix, "now", complete_with_limit) == "ok"
    assert attempts == [16, 8, 4]


def test_qwen_speaker_role_caps_max_tokens_to_64(monkeypatch):
    from core.translation.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    request = Mock(side_effect=[
        {"choices": [{"message": {"content": "Long Speaker Name"}}]},
        {"choices": [{"message": {"content": "Bản dịch thoại"}}]},
    ])
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", request)

    long_text = "長い名前" * 20
    translator.translate_contextual(long_text, role="speaker", rules="", speaker="", history=())
    translator.translate_contextual(long_text, role="dialogue", rules="", speaker="", history=())

    speaker_payload = request.call_args_list[0].args[1]
    dialogue_payload = request.call_args_list[1].args[1]
    assert speaker_payload["max_tokens"] == 64
    assert dialogue_payload["max_tokens"] == min(512, max(132, len(long_text) * 2))


def test_qwen_sse_context_limit_error_closes_socket_and_retries_cleanly(monkeypatch):
    import json
    import socket
    from threading import Thread

    from core.translation.live_qwen import QwenTranslator

    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    seen_turn_counts = []

    def serve():
        # Connection 1: sends an SSE mid-stream context error and holds socket open until client closes it.
        c1, _ = server.accept()
        with c1:
            buf = b""
            while b"\r\n\r\n" not in buf:
                buf += c1.recv(4096)
            head, body = buf.split(b"\r\n\r\n", 1)
            length = int(next(l.split(":", 1)[1] for l in head.decode().split("\r\n") if l.lower().startswith("content-length:")))
            while len(body) < length:
                body += c1.recv(4096)
            req1 = json.loads(body[:length].decode("utf-8"))
            seen_turn_counts.append((len(req1["messages"]) - 2) // 2)
            c1.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
            )
            c1.sendall(_sse_response_bytes([
                {"error": {"message": "exceeds context size"}},
            ]))

        # Connection 2: retry with binary-halved history arrives on a clean socket and succeeds.
        c2, _ = server.accept()
        with c2:
            buf2 = b""
            while b"\r\n\r\n" not in buf2:
                buf2 += c2.recv(4096)
            head2, body2 = buf2.split(b"\r\n\r\n", 1)
            length2 = int(next(l.split(":", 1)[1] for l in head2.decode().split("\r\n") if l.lower().startswith("content-length:")))
            while len(body2) < length2:
                body2 += c2.recv(4096)
            req2 = json.loads(body2[:length2].decode("utf-8"))
            seen_turn_counts.append((len(req2["messages"]) - 2) // 2)
            c2.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
            )
            c2.sendall(_sse_response_bytes([
                {"choices": [{"delta": {"content": "Xin "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "chào."}, "finish_reason": "stop"}]},
                "[DONE]",
            ]))

    server.settimeout(2)
    thread = Thread(target=serve, daemon=True)
    thread.start()

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 2000)
    translator._base_url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(translator, "_start", Mock())
    deltas = []
    history = tuple(("sp", f"s{i}", f"t{i}") for i in range(4))
    try:
        result = translator.translate_contextual(
            "Hello", role="dialogue", rules="", speaker="sp", history=history, on_delta=deltas.append,
        )
        thread.join(timeout=2)
    finally:
        translator.close()
        server.close()

    assert result == "Xin chào."
    assert deltas == ["Xin", "Xin chào."]
    assert seen_turn_counts == [4, 2]
    assert translator._kv_turns == history[-2:]


def test_qwen_cancel_during_connect_closes_local_socket_without_leaking(monkeypatch):
    from threading import Event

    from core.translation import live_qwen
    from core.translation.live_qwen import QwenCancelledError, QwenTranslator

    created = []
    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    translator._base_url = "http://127.0.0.1:4321"
    monkeypatch.setattr(translator, "_start", Mock())

    class ConnectRaceConn:
        def __init__(self, host, port, timeout=None):
            self.sock = None
            self.closed = False
            created.append(self)

        def connect(self):
            # Simulate cancel() clearing self._conn before connect() assigns self.sock.
            translator.cancel()
            self.sock = Mock()

        def request(self, *a, **kw):
            raise AssertionError("request() should not run after cancel during connect()")

        def close(self):
            self.closed = True
            self.sock = None

    monkeypatch.setattr(live_qwen.http.client, "HTTPConnection", ConnectRaceConn)
    cancel_ev = Event()
    with pytest.raises(QwenCancelledError):
        translator.translate_contextual(
            "Hello", role="dialogue", rules="", speaker="", history=(),
            on_delta=lambda _: None, cancel_event=cancel_ev,
        )
    assert len(created) == 1
    assert created[0].closed is True
    assert created[0].sock is None
    assert translator._conn is None


def test_qwen_sse_truncated_stream_without_done_raises_and_discards_socket(monkeypatch):
    import http.client
    import socket
    from threading import Thread

    from core.translation.live_qwen import QwenTranslator

    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]

    def serve():
        try:
            # Connection 1: send partial SSE chunk without [DONE] and close TCP connection abruptly.
            c1, _ = server.accept()
            with c1:
                buf = b""
                while b"\r\n\r\n" not in buf:
                    buf += c1.recv(4096)
                head, body = buf.split(b"\r\n\r\n", 1)
                length = int(next(l.split(":", 1)[1] for l in head.decode().split("\r\n") if l.lower().startswith("content-length:")))
                while len(body) < length:
                    body += c1.recv(4096)
                c1.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
                )
                c1.sendall(_sse_response_bytes([
                    {"choices": [{"delta": {"content": "Xin "}, "finish_reason": None}]},
                ]))

            # Connection 2: clean completion with [DONE].
            c2, _ = server.accept()
            with c2:
                buf2 = b""
                while b"\r\n\r\n" not in buf2:
                    buf2 += c2.recv(4096)
                head2, body2 = buf2.split(b"\r\n\r\n", 1)
                length2 = int(next(l.split(":", 1)[1] for l in head2.decode().split("\r\n") if l.lower().startswith("content-length:")))
                while len(body2) < length2:
                    body2 += c2.recv(4096)
                c2.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
                )
                c2.sendall(_sse_response_bytes([
                    {"choices": [{"delta": {"content": "Ổn định."}, "finish_reason": "stop"}]},
                    "[DONE]",
                ]))
        except OSError:
            return

    server.settimeout(3)
    thread = Thread(target=serve, daemon=True)
    thread.start()

    translator = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    translator._base_url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(translator, "_start", Mock())
    deltas = []
    try:
        with pytest.raises(RuntimeError) as exc_info:
            translator.translate_contextual(
                "Hello", role="dialogue", rules="", speaker="", history=(), on_delta=deltas.append,
            )
        assert isinstance(exc_info.value.__cause__, http.client.IncompleteRead)
        assert deltas == ["Xin"]
        assert translator._conn is None

        # Next request opens a fresh connection and completes normally.
        assert translator.translate_contextual(
            "Next", role="dialogue", rules="", speaker="", history=(), on_delta=lambda _: None,
        ) == "Ổn định."
        thread.join(timeout=2)
    finally:
        translator.close()
        server.close()


def test_qwen_retries_connection_aborted_on_stale_keepalive_socket(monkeypatch):
    from core.translation import live_qwen

    created = []

    class FakeResponse:
        def __init__(self, body: bytes, keep_alive: str | None = None):
            self.status = 200
            self.reason = "OK"
            self.headers = {}
            self.will_close = False
            self.chunked = False
            self.length = len(body)
            self._body = body
            self._keep_alive = keep_alive

        def getheader(self, name, default=None):
            if name.casefold() == "keep-alive":
                return self._keep_alive
            return default

        def read(self):
            return self._body

        def close(self):
            pass

    class FakeConnection:
        def __init__(self, host, port, timeout=None):
            self.host, self.port, self.timeout = host, port, timeout
            self.sock = Mock()
            self.closed = False
            self.calls = 0
            self.index = len(created)
            created.append(self)

        def request(self, method, endpoint, body=None, headers=None):
            self.calls += 1
            # Simulate Windows WinError 10053 when writing to a server-closed keep-alive socket.
            if self.index == 0 and self.calls == 2:
                raise ConnectionAbortedError(10053, "An established connection was aborted by the software in your host machine")

        def getresponse(self):
            return FakeResponse(b'{"choices":[{"message":{"content":"Xin chao"}}]}')

        def close(self):
            self.closed = True

    monkeypatch.setattr(live_qwen.http.client, "HTTPConnection", FakeConnection)
    translator = live_qwen.QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    translator._base_url = "http://127.0.0.1:4321"
    monkeypatch.setattr(translator, "_start", Mock())
    try:
        assert translator(["Hello"]) == ["Xin chao"]
        assert len(created) == 1
        # Second call hits WinError 10053 on stale conn[0] -> reconnects once on conn[1] -> succeeds!
        assert translator(["World"]) == ["Xin chao"]
        assert len(created) == 2
        assert created[0].closed is True
        assert created[1].closed is False
    finally:
        translator.close()


def test_qwen_proactively_rotates_connection_before_keepalive_timeout_or_max(monkeypatch):
    from core.translation import live_qwen

    clock = [100.0]
    monkeypatch.setattr(live_qwen, "monotonic", lambda: clock[0])
    created = []
    keep_alive_header = ["timeout=5, max=100"]

    class FakeResponse:
        def __init__(self, body: bytes):
            self.status = 200
            self.reason = "OK"
            self.headers = {}
            self.will_close = False
            self.chunked = False
            self.length = len(body)
            self._body = body
            self._ka = keep_alive_header[0]

        def getheader(self, name, default=None):
            if name.casefold() == "keep-alive":
                return self._ka
            return default

        def read(self):
            return self._body

        def close(self):
            pass

    class FakeConnection:
        def __init__(self, host, port, timeout=None):
            self.sock = Mock()
            self.closed = False
            created.append(self)

        def request(self, method, endpoint, body=None, headers=None):
            pass

        def getresponse(self):
            return FakeResponse(b'{"choices":[{"message":{"content":"OK"}}]}')

        def close(self):
            self.closed = True

    monkeypatch.setattr(live_qwen.http.client, "HTTPConnection", FakeConnection)
    translator = live_qwen.QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000)
    translator._base_url = "http://127.0.0.1:4321"
    monkeypatch.setattr(translator, "_start", Mock())
    try:
        assert translator(["Line 1"]) == ["OK"]
        assert len(created) == 1

        # Within keep-alive window (2s < 4.5s) -> reuses conn[0].
        clock[0] += 2.0
        assert translator(["Line 2"]) == ["OK"]
        assert len(created) == 1

        # Idle past safety margin (4.6s >= 4.5s) -> closes conn[0] proactively and opens conn[1].
        clock[0] += 4.6
        assert translator(["Line 3"]) == ["OK"]
        assert len(created) == 2
        assert created[0].closed is True

        # Server signals max=1 (last allowed request on this connection) -> closes conn[1] before next call.
        keep_alive_header[0] = "timeout=5, max=1"
        clock[0] += 0.5
        assert translator(["Line 4"]) == ["OK"]
        assert len(created) == 2
        clock[0] += 0.5
        assert translator(["Line 5"]) == ["OK"]
        assert len(created) == 3
        assert created[1].closed is True
    finally:
        translator.close()


def test_qwen_deduplicates_crop_rules_matching_global_rules_in_text_and_vision(monkeypatch):
    import numpy as np

    from core.translation.live_qwen import QwenTranslator, _normalize_rule_paragraph

    # Direct unit test of _normalize_rule_paragraph
    assert _normalize_rule_paragraph("  Keep   names.\t\r\n\r\n  Use  tôi.  ") == "Keep names.\nUse tôi."
    assert _normalize_rule_paragraph("  \t \n\n  ") == ""

    global_rules = (
        "Role: Dialogue\n"
        "Keep official names.\nLine two of global.\n\n"
        "Use natural Vietnamese.\n\n"
        "Third global paragraph."
    )
    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000,
        rules=global_rules, mmproj_path=Path("mmproj.gguf"),
    )
    assert translator._global_rules == (
        "Keep official names.\nLine two of global.\n\n"
        "Use natural Vietnamese.\n\n"
        "Third global paragraph."
    )
    assert translator._global_rule_paragraphs == frozenset({
        "Keep official names.\nLine two of global.",
        "Use natural Vietnamese.",
        "Third global paragraph.",
    })

    text_request = Mock(return_value={"choices": [{"message": {"content": "Xin chào."}}]})
    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", text_request)

    # 1. Exact duplicate of full global rules -> omit crop rule section completely.
    translator.translate_contextual(
        "こんにちは", role="dialogue",
        rules=translator._global_rules,
        speaker="Alice", history=(),
    )
    user_msg = text_request.call_args.args[1]["messages"][-1]["content"]
    assert "Quy tắc của vùng hiện tại:" not in user_msg
    assert "Keep official names." not in user_msg

    # 2. Exact subset of paragraphs (2 of 3) with CRLF, bare CR, and extra whitespace -> omit completely.
    translator.translate_contextual(
        "こんにちは", role="dialogue",
        rules="  Keep   official\tnames.  \r\n  Line two   of global.\r\n\r\n  Use   natural Vietnamese. \r",
        speaker="Alice", history=(),
    )
    user_msg_ws = text_request.call_args.args[1]["messages"][-1]["content"]
    assert "Quy tắc của vùng hiện tại:" not in user_msg_ws

    # 3. Mixed duplicate + new paragraphs -> keep ONLY the new paragraphs in order.
    translator.translate_contextual(
        "こんにちは", role="dialogue",
        rules="Keep official names.\nLine two of global.\n\nSpeak gently.\n\nUse natural Vietnamese.\n\nKeep honorifics.",
        speaker="Alice", history=(),
    )
    user_msg_mixed = text_request.call_args.args[1]["messages"][-1]["content"]
    assert user_msg_mixed.startswith("Quy tắc của vùng hiện tại:\nSpeak gently.\n\nKeep honorifics.\n\n")
    assert "Keep official names." not in user_msg_mixed
    assert "Use natural Vietnamese." not in user_msg_mixed

    # 4. Completely distinct crop rule -> kept verbatim in current message.
    translator.translate_contextual(
        "こんにちは", role="dialogue",
        rules="Use casual slang.",
        speaker="Alice", history=(),
    )
    user_msg_distinct = text_request.call_args.args[1]["messages"][-1]["content"]
    assert user_msg_distinct.startswith("Quy tắc của vùng hiện tại:\nUse casual slang.\n\n")

    # 4b. Contradictory / partial substrings are NEVER dropped (exact paragraph match only).
    for global_text, crop_text in (
        ("Do not use em.", "use em."),
        ("Do NOT: Use em.", "Use em."),
        ("Alice: xưng tôi", "xưng tôi"),
        ("Keep official names.\nLine two of global.", "Keep official names."),
    ):
        sub_translator = QwenTranslator(
            Path("test.gguf"), Path("llama-server.exe"), 3000, rules=global_text,
        )
        assert sub_translator._deduplicate_crop_rules(crop_text) == crop_text
        sub_req = Mock(return_value={"choices": [{"message": {"content": "Xin chào."}}]})
        monkeypatch.setattr(sub_translator, "_start", Mock())
        monkeypatch.setattr(sub_translator, "_request", sub_req)
        sub_translator.translate_contextual(
            "こんにちは", role="dialogue", rules=crop_text, speaker="Alice", history=(),
        )
        sent_user = sub_req.call_args.args[1]["messages"][-1]["content"]
        assert sent_user.startswith(f"Quy tắc của vùng hiện tại:\n{crop_text}\n\n")

    # 5. Vision (translate_image): exact duplicate omitted, mixed keeps only new paragraphs, distinct stays verbatim.
    vision_request = Mock(return_value={
        "choices": [{"message": {"content": '{"status":"readable","source":"おはよう","translation":"Chào."}'}}],
    })
    monkeypatch.setattr(translator, "_request", vision_request)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    translator.translate_image(
        frame, role="dialogue",
        rules="Keep official names.\r\nLine two of global.\r\n\r\nUse natural Vietnamese.",
        speaker="Alice", history=(),
    )
    vision_dup = vision_request.call_args.args[1]["messages"][-1]["content"][1]["text"]
    assert "Quy tắc của vùng hiện tại:" not in vision_dup

    translator.translate_image(
        frame, role="dialogue",
        rules="Use natural Vietnamese.\n\nOnly new vision rule.",
        speaker="Alice", history=(),
    )
    vision_mixed = vision_request.call_args.args[1]["messages"][-1]["content"][1]["text"]
    assert vision_mixed.startswith("Quy tắc của vùng hiện tại:\nOnly new vision rule.\n\n")
    assert "Use natural Vietnamese." not in vision_mixed

    translator.translate_image(
        frame, role="dialogue",
        rules="Distinct vision rule.",
        speaker="Alice", history=(),
    )
    vision_distinct = vision_request.call_args.args[1]["messages"][-1]["content"][1]["text"]
    assert vision_distinct.startswith("Quy tắc của vùng hiện tại:\nDistinct vision rule.\n\n")
    assert "Distinct vision rule." not in vision_request.call_args.args[1]["messages"][0]["content"]

    # 6. No global rules -> crop rules returned stripped verbatim.
    no_global = QwenTranslator(Path("test.gguf"), Path("llama-server.exe"), 3000, rules="")
    assert no_global._deduplicate_crop_rules("  Custom rule.  ") == "Custom rule."


def test_qwen_temperature_applies_to_dialogue_and_keeps_speaker_zero(monkeypatch):
    import numpy as np
    from core.translation.live_qwen import QwenTranslator

    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000,
        mmproj_path=Path("mmproj.gguf"), temperature=0.1 + 0.2,
    )
    payloads = []

    def fake_request(endpoint, payload=None, *, timeout=90):
        payloads.append(payload)
        if payload.get("response_format"):
            return {"choices": [{"message": {"content": '{"status":"readable","source":"アトリ","translation":"Atri"}'}}]}
        return {"choices": [{"message": {"content": "Xin chào"}}]}

    monkeypatch.setattr(translator, "_start", Mock())
    monkeypatch.setattr(translator, "_request", fake_request)

    assert translator(["こんにちは"]) == ["Xin chào"]
    assert translator.translate_contextual(
        "アトリ", role="speaker", rules="", speaker="", history=[],
    ) == "Xin chào"
    assert translator.translate_contextual(
        "こんにちは", role="dialogue", rules="", speaker="Atri", history=[],
    ) == "Xin chào"
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    assert translator.translate_image(frame, role="speaker", rules="", speaker="", history=[]) == ("アトリ", "Atri")
    assert translator.translate_image(frame, role="dialogue", rules="", speaker="Atri", history=[]) == ("アトリ", "Atri")

    translator.set_temperature(1.5)
    assert translator.translate_contextual(
        "ありがとう", role="dialogue", rules="", speaker="Atri", history=[],
    ) == "Xin chào"
    translator.set_temperature(0.0)
    assert translator(["ありがとう"]) == ["Xin chào"]
    assert [p["temperature"] for p in payloads] == [0.3, 0, 0.3, 0, 0.3, 1.5, 0]
    assert type(payloads[-1]["temperature"]) is int

    for bad in (-0.1, 1.6, True, "0.5", float("nan")):
        with pytest.raises(ValueError, match="temperature"):
            translator.set_temperature(bad)


def test_qwen_p0_consistent_template_sampler_dynamic_watermark_and_gpu_offload(tmp_path, monkeypatch):
    from core.translation import live_qwen
    from core.translation.live_qwen import QwenTranslator

    model, server = tmp_path / "m.gguf", tmp_path / "llama-server.exe"
    model.touch()
    server.touch()

    popen_cmds = []

    class FakeProc:
        pid = 1234

        def poll(self):
            return None

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        popen_cmds.append(cmd)
        log = kwargs.get("stdout")
        if log is not None:
            log.write(b"load_tensors: offloaded 29/33 layers to GPU\n")
            log.flush()
        return FakeProc()

    monkeypatch.setattr(live_qwen.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(live_qwen, "_kill_with_worker", lambda _: None)

    translator = QwenTranslator(model, server, 4000, thinking=False, temperature=0.7)
    captured_payloads = []

    def fake_request(endpoint, payload=None, *, timeout=90):
        if endpoint == "/health":
            return {"status": "ok"}
        captured_payloads.append(payload)
        return {
            "choices": [{"message": {"content": "Xin chào."}}],
            "usage": {"total_tokens": 500},
            "timings": {"cache_n": 300, "prompt_n": 20, "prompt_ms": 40.0, "predicted_n": 5, "predicted_ms": 60.0},
        }

    monkeypatch.setattr(translator, "_request", fake_request)
    try:
        res = translator.translate_contextual(
            "おはよう", role="dialogue", rules="", speaker="", history=(),
        )
        assert res == "Xin chào."
        # 1. Consistent non-thinking chat template file + -t threads passed to llama-server.
        cmd = popen_cmds[0]
        assert "-t" in cmd
        assert "--chat-template-file" in cmd
        tmpl_path = Path(cmd[cmd.index("--chat-template-file") + 1])
        assert tmpl_path.is_file()
        assert "<think>\\n\\n</think>\\n\\n" in tmpl_path.read_text(encoding="utf-8")
        # 2. GPU offload inspection detects partial CPU spill (29/33).
        assert translator.gpu_layers_offloaded == (29, 33)
        assert translator.gpu_offload_partial is True
        # 3. Timings recorded and tighter sampler applied when temperature > 0.
        assert translator.last_timings["cache_n"] == 300
        assert captured_payloads[0]["top_k"] == 20
        assert captured_payloads[0]["top_p"] == 0.82
        assert captured_payloads[0]["min_p"] == 0.08
        assert captured_payloads[0]["repeat_penalty"] == 1.05
        # 4. Dynamic watermark slack expands beyond 4 when context has plenty of headroom (500 / 4000).
        assert translator._watermark_slack() > 4
        # 5. Speaker role uses temp=0 and omits noisy sampler params.
        translator.translate_contextual("アリス", role="speaker", rules="", speaker="", history=())
        assert captured_payloads[1]["temperature"] == 0
        assert "top_k" not in captured_payloads[1]
    finally:
        translator.close()
    # Temp chat template file cleaned up on close.
    assert not tmpl_path.exists()
    assert translator.gpu_layers_offloaded is None


def test_qwen_launch_plan_selects_cuda_dflash_and_falls_back_on_startup_failure(tmp_path, monkeypatch):
    from core.translation import live_qwen
    from core.translation.live_qwen import QwenTranslator, resolve_qwen_launch_plan

    model = tmp_path / "Qwen3.5-4B-Q4_K_M.gguf"
    dflash = tmp_path / "Qwen3.5-4B-DFlash.gguf"
    vulkan = tmp_path / "vulkan" / "llama-server.exe"
    cuda = tmp_path / "cuda" / "llama-server.exe"
    vulkan.parent.mkdir()
    cuda.parent.mkdir()
    model.write_bytes(b"GGUF")
    dflash.write_bytes(b"GGUF")
    vulkan.touch()
    cuda.touch()

    # Fake file sizes in MiB: 2800 MiB model, 433 MiB DFlash.
    sizes_mib = {model: 2800.0, dflash: 433.0}
    monkeypatch.setattr(live_qwen, "_file_mib", lambda p: sizes_mib.get(p, 0.0))

    # 1. Auto prefers Vulkan whenever Vulkan is installed (even on an 8+ GB NVIDIA GPU with CUDA present).
    plan_auto_vk = resolve_qwen_launch_plan(
        backend="auto", vulkan_server=vulkan, cuda_server=cuda, model_path=model,
        dflash_path=dflash, speculative=False, vram_mib=(6200, 8192),
    )
    assert plan_auto_vk.backend == "vulkan"
    assert plan_auto_vk.server_path == vulkan
    assert plan_auto_vk.dflash_path is None
    assert plan_auto_vk.kv_q8 is False

    # 1b. Auto falls back to CUDA only when Vulkan is missing and CUDA is installed.
    missing_vulkan = tmp_path / "vulkan" / "missing-server.exe"
    plan_auto_cuda = resolve_qwen_launch_plan(
        backend="auto", vulkan_server=missing_vulkan, cuda_server=cuda, model_path=model,
        dflash_path=dflash, speculative=True, vram_mib=(6200, 8192),
    )
    assert plan_auto_cuda.backend == "cuda"
    assert plan_auto_cuda.server_path == cuda
    assert plan_auto_cuda.dflash_path == dflash
    assert plan_auto_cuda.kv_q8 is False

    # 2. Explicit CUDA on 8+ GB GPU (6200 MiB >= 2800 + 433 + 2200 = 5433): picks CUDA + DFlash.
    plan_ok = resolve_qwen_launch_plan(
        backend="cuda", vulkan_server=vulkan, cuda_server=cuda, model_path=model,
        dflash_path=dflash, speculative=True, vram_mib=(6200, 8192),
    )
    assert plan_ok.backend == "cuda"
    assert plan_ok.server_path == cuda
    assert plan_ok.dflash_path == dflash
    assert plan_ok.kv_q8 is False

    # 2b. 6 GB GPU (even idle at 5200 MiB free < 5433): picks CUDA WITHOUT DFlash so it never spills to Shared RAM!
    plan_6gb = resolve_qwen_launch_plan(
        backend="cuda", vulkan_server=vulkan, cuda_server=cuda, model_path=model,
        dflash_path=dflash, speculative=True, vram_mib=(5200, 6144),
    )
    assert plan_6gb.backend == "cuda"
    assert plan_6gb.dflash_path is None
    assert plan_6gb.kv_q8 is False

    # 2c. Tight 6 GB VRAM on explicit CUDA (3700 MiB free < 2800+1100): enables kv_q8=True without DFlash.
    plan_tight = resolve_qwen_launch_plan(
        backend="cuda", vulkan_server=vulkan, cuda_server=cuda, model_path=model,
        dflash_path=dflash, speculative=True, vram_mib=(3700, 6144),
    )
    assert plan_tight.backend == "cuda"
    assert plan_tight.dflash_path is None
    assert plan_tight.kv_q8 is True

    # 3. Auto with tight VRAM still chooses Vulkan, disables DFlash & kv_q8!
    plan_low = resolve_qwen_launch_plan(
        backend="auto", vulkan_server=vulkan, cuda_server=cuda, model_path=model,
        dflash_path=dflash, speculative=True, vram_mib=(3100, 6144),
    )
    assert plan_low.backend == "vulkan"
    assert plan_low.server_path == vulkan
    assert plan_low.dflash_path is None
    assert plan_low.kv_q8 is False

    # 4. Explicit vulkan NEVER enables kv_q8 even on tight VRAM.
    plan_vk = resolve_qwen_launch_plan(
        backend="vulkan", vulkan_server=vulkan, cuda_server=cuda, model_path=model,
        dflash_path=dflash, speculative=True, vram_mib=(3700, 6144),
    )
    assert plan_vk.backend == "vulkan"
    assert plan_vk.kv_q8 is False

    # 5. Startup failure with DFlash automatically retries once without DFlash, and auto+Vulkan gets -ctxcp 3/-cram 0/-bs!
    monkeypatch.setattr(live_qwen, "_nvidia_vram_mib", lambda: (6200, 8192))
    monkeypatch.setattr(live_qwen, "_kill_with_worker", lambda _: None)
    launched_cmds = []
    launched_envs = []

    class FakeProc:
        pid = 99

        def poll(self):
            return None

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 0

    def record_popen(cmd, **kw):
        launched_cmds.append(cmd)
        launched_envs.append(kw.get("env") or {})
        return FakeProc()

    monkeypatch.setattr(live_qwen.subprocess, "Popen", record_popen)
    attempts = [0]

    def fake_wait():
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("Vulkan OOM with DFlash")

    translator = QwenTranslator(
        model, vulkan, 3000, backend="auto", cuda_server_path=cuda, dflash_path=dflash, speculative=True,
    )
    monkeypatch.setattr(translator, "_wait_until_ready", fake_wait)
    try:
        translator._start()
        assert len(launched_cmds) == 2
        assert "--spec-type" in launched_cmds[0] and "draft-dflash" in launched_cmds[0]
        assert launched_cmds[0][launched_cmds[0].index("--fit-target") + 1] == "2400"
        assert "-fa" not in launched_cmds[0]
        assert "GGML_CUDA_DISABLE_GRAPHS" not in launched_envs[0]
        assert "--spec-type" not in launched_cmds[1]
        assert "-bs" in launched_cmds[1]
        assert "-ctxcp" in launched_cmds[1] and launched_cmds[1][launched_cmds[1].index("-ctxcp") + 1] == "3"
        assert "-cram" in launched_cmds[1] and launched_cmds[1][launched_cmds[1].index("-cram") + 1] == "0"
        assert "--no-cache-idle-slots" in launched_cmds[1]
        assert launched_cmds[1][launched_cmds[1].index("--fit-target") + 1] == "384"
        assert translator.active_backend == "vulkan"
        assert translator.active_speculative is False
    finally:
        translator.close()

    # 6. Explicit CUDA passes -fa on and GGML_CUDA_DISABLE_GRAPHS=1.
    launched_cmds.clear()
    launched_envs.clear()
    cuda_translator = QwenTranslator(
        model, vulkan, 3000, backend="cuda", cuda_server_path=cuda, dflash_path=dflash, speculative=False,
    )
    monkeypatch.setattr(cuda_translator, "_wait_until_ready", lambda: None)
    try:
        cuda_translator._start()
        assert len(launched_cmds) == 1
        assert "-fa" in launched_cmds[0]
        assert "-bs" in launched_cmds[0]
        assert "-ctxcp" in launched_cmds[0]
        assert launched_envs[0].get("GGML_CUDA_DISABLE_GRAPHS") == "1"
        assert cuda_translator.active_backend == "cuda"
    finally:
        cuda_translator.close()


def test_qwen_launch_plan_prefers_eagle3_on_6gb_vulkan_and_falls_back_on_failure(tmp_path, monkeypatch):
    from core.translation import live_qwen
    from core.translation.live_qwen import QwenTranslator, resolve_qwen_launch_plan

    model = tmp_path / "Qwen3.5-4B-Q4_K_M.gguf"
    eagle3 = tmp_path / "Qwen3.5-4B-Eagle3-MangaLens-v2-Q4_K_M.gguf"
    dflash = tmp_path / "Qwen3.5-4B-DFlash.gguf"
    vulkan = tmp_path / "vulkan" / "llama-server.exe"
    vulkan.parent.mkdir()
    model.write_bytes(b"GGUF")
    eagle3.write_bytes(b"GGUF")
    dflash.write_bytes(b"GGUF")
    vulkan.touch()

    sizes_mib = {model: 2890.0, eagle3: 178.5, dflash: 433.0}
    monkeypatch.setattr(live_qwen, "_file_mib", lambda p: sizes_mib.get(p, 0.0))

    # 1. On 6 GB GPU (5200 MiB free >= 2890 + 178.5 + 600 = 3668.5), prefers EAGLE-3 over DFlash on Vulkan.
    plan_6gb = resolve_qwen_launch_plan(
        backend="auto", vulkan_server=vulkan, cuda_server=None, model_path=model,
        dflash_path=dflash, eagle3_path=eagle3, speculative=True, vram_mib=(5200, 6144),
    )
    assert plan_6gb.backend == "vulkan"
    assert plan_6gb.eagle3_path == eagle3
    assert plan_6gb.dflash_path is None

    # 2. Tight VRAM (< 3668.5 MiB free) skips EAGLE-3 cleanly.
    plan_low = resolve_qwen_launch_plan(
        backend="vulkan", vulkan_server=vulkan, cuda_server=None, model_path=model,
        eagle3_path=eagle3, speculative=True, vram_mib=(3400, 4096),
    )
    assert plan_low.eagle3_path is None

    # 3. Disabled when thinking=True or Vision projector is set.
    plan_think = resolve_qwen_launch_plan(
        backend="vulkan", vulkan_server=vulkan, cuda_server=None, model_path=model,
        eagle3_path=eagle3, speculative=True, thinking=True, vram_mib=(5200, 6144),
    )
    assert plan_think.eagle3_path is None

    # 4. Launch passes draft-eagle3, n_max=2, -b 512 -ub 128, --fit-target 1100, -ctxcp 3, and retries cleanly on failure.
    monkeypatch.setattr(live_qwen, "_nvidia_vram_mib", lambda: (5200, 6144))
    monkeypatch.setattr(live_qwen, "_kill_with_worker", lambda _: None)
    launched_cmds = []

    class FakeProc:
        pid = 101
        def poll(self): return None
        def kill(self): pass
        def wait(self, timeout=None): return 0

    def record_popen(cmd, **kw):
        launched_cmds.append(cmd)
        return FakeProc()

    monkeypatch.setattr(live_qwen.subprocess, "Popen", record_popen)
    attempts = [0]

    def fake_wait():
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("Simulated EAGLE-3 startup error")

    translator = QwenTranslator(
        model, vulkan, 2500, backend="vulkan", eagle3_path=eagle3, dflash_path=dflash, speculative=True,
    )
    monkeypatch.setattr(translator, "_wait_until_ready", fake_wait)
    try:
        translator._start()
        assert len(launched_cmds) == 2
        cmd0 = launched_cmds[0]
        assert cmd0[cmd0.index("--spec-type") + 1] == "draft-eagle3"
        assert cmd0[cmd0.index("--spec-draft-model") + 1] == str(eagle3.resolve())
        assert cmd0[cmd0.index("--spec-draft-n-max") + 1] == "2"
        assert cmd0[cmd0.index("-b") + 1] == "512"
        assert cmd0[cmd0.index("-ub") + 1] == "128"
        assert cmd0[cmd0.index("--fit-target") + 1] == "1100"
        assert "-ctxcp" in cmd0 and cmd0[cmd0.index("-ctxcp") + 1] == "3"
        assert "-bs" not in cmd0
        # Fallback retry disables speculative decoding and restores -bs + --fit-target 384.
        cmd1 = launched_cmds[1]
        assert "--spec-type" not in cmd1
        assert "-bs" in cmd1
        assert cmd1[cmd1.index("--fit-target") + 1] == "384"
        assert translator.active_speculative is False
    finally:
        translator.close()


def test_qwen_launch_plan_selects_explicit_speculative_modes_v1_v2_v3_dflash_and_none(tmp_path, monkeypatch):
    from core.translation import live_qwen
    from core.translation.live_qwen import resolve_qwen_launch_plan

    model = tmp_path / "Qwen3.5-4B-UD-Q5_K_XL.gguf"
    v1 = tmp_path / "Qwen3.5-4B-Eagle3-Live-Trans-v1-Q4_K_M.gguf"
    v2 = tmp_path / "Qwen3.5-4B-Eagle3-Live-Trans-v2-Q4_K_M.gguf"
    v3 = tmp_path / "Qwen3.5-4B-Eagle3-Live-Trans-v3-Q4_K_M.gguf"
    dflash = tmp_path / "Qwen3.5-4B-DFlash.gguf"
    vulkan = tmp_path / "vulkan" / "llama-server.exe"
    vulkan.parent.mkdir()
    for path in (model, v1, v2, v3, dflash):
        path.write_bytes(b"GGUF")
    vulkan.touch()

    sizes = {model: 3100.0, v1: 138.2, v2: 178.5, v3: 129.1, dflash: 433.0}
    monkeypatch.setattr(live_qwen, "_file_mib", lambda p: sizes.get(p, 0.0))

    common = dict(
        backend="vulkan", vulkan_server=vulkan, cuda_server=None, model_path=model,
        dflash_path=dflash, eagle3_v1_path=v1, eagle3_v2_path=v2, eagle3_v3_path=v3, vram_mib=(6000, 8192),
    )
    p_none = resolve_qwen_launch_plan(**common, speculative="none")
    assert p_none.eagle3_path is None and p_none.dflash_path is None

    p_v1 = resolve_qwen_launch_plan(**common, speculative="eagle3_v1")
    assert p_v1.eagle3_path == v1 and p_v1.eagle3_n_max == 1 and p_v1.dflash_path is None

    p_v2 = resolve_qwen_launch_plan(**common, speculative="eagle3_v2")
    assert p_v2.eagle3_path == v2 and p_v2.eagle3_n_max == 2 and p_v2.dflash_path is None

    p_v3 = resolve_qwen_launch_plan(**common, speculative="eagle3_v3")
    assert p_v3.eagle3_path == v3 and p_v3.eagle3_n_max == 2 and p_v3.dflash_path is None

    p_auto = resolve_qwen_launch_plan(**common, speculative=True)
    assert p_auto.eagle3_path == v3 and p_auto.eagle3_n_max == 2 and p_auto.dflash_path is None

    p_df = resolve_qwen_launch_plan(**common, speculative="dflash")
    assert p_df.dflash_path == dflash and p_df.eagle3_path is None

    v4 = tmp_path / "eagle3_v4.gguf"
    v5 = tmp_path / "eagle3_v5.gguf"
    v4.write_bytes(b"GGUF")
    v5.write_bytes(b"GGUF")
    sizes[v4] = 121.0
    sizes[v5] = 121.0
    p_v4 = resolve_qwen_launch_plan(**common, eagle3_v4_path=v4, eagle3_v5_path=v5, speculative="eagle3_v4")
    assert p_v4.eagle3_path == v4 and p_v4.eagle3_n_max == 2 and p_v4.dflash_path is None
    p_v5 = resolve_qwen_launch_plan(**common, eagle3_v4_path=v4, eagle3_v5_path=v5, speculative="eagle3_v5")
    assert p_v5.eagle3_path == v5 and p_v5.eagle3_n_max == 2 and p_v5.dflash_path is None
    # v4/v5 never fall back to legacy 248k eagle3_path when their dedicated path is missing
    p_v5_missing = resolve_qwen_launch_plan(**common, eagle3_path=v3, eagle3_v5_path=None, speculative="eagle3_v5")
    assert p_v5_missing.eagle3_path is None


def test_qwen_vision_fast_mode_skips_source_schema_and_streams_translation(monkeypatch):
    import json
    import numpy as np
    from core.translation import live_qwen
    from core.translation.live_qwen import QwenTranslator

    body_bytes = _sse_response_bytes([
        {"choices": [{"delta": {"content": '{"status":"readable","translation":"Chào'}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": ' buổi sáng."}'}, "finish_reason": "stop"}], "usage": {"total_tokens": 55}},
        "[DONE]",
    ], chunked=False)

    sent_payloads = []

    class FakeResp:
        status = 200
        reason = "OK"
        headers = {}
        will_close = True
        chunked = False
        length = None

        def __init__(self):
            self._lines = body_bytes.splitlines(keepends=True)
            self._pos = 0

        def readline(self):
            if self._pos >= len(self._lines):
                return b""
            line = self._lines[self._pos]
            self._pos += 1
            return line

        def read(self):
            return b""

    class FakeConn:
        def __init__(self, *a, **kw):
            self.sock = Mock()

        def request(self, method, endpoint, body=None, headers=None):
            if body:
                sent_payloads.append(json.loads(body.decode("utf-8")))

        def getresponse(self):
            return FakeResp()

        def close(self):
            pass

    monkeypatch.setattr(live_qwen.http.client, "HTTPConnection", FakeConn)
    translator = QwenTranslator(
        Path("test.gguf"), Path("llama-server.exe"), 3000,
        mmproj_path=Path("mmproj.gguf"), vision_fast=True,
    )
    translator._base_url = "http://127.0.0.1:4321"
    monkeypatch.setattr(translator, "_start", Mock())
    deltas = []
    sources = []
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    try:
        src, tr = translator.translate_image(
            frame, role="dialogue", rules="", speaker="Alice", history=(),
            on_source=sources.append, on_delta=deltas.append,
        )
    finally:
        translator.close()

    assert (src, tr) == ("[Ảnh]", "Chào buổi sáng.")
    assert sources == []
    assert deltas == ["Chào", "Chào buổi sáng."]
    assert sent_payloads[0]["response_format"]["schema"]["required"] == ["status", "translation"]
    assert "source" not in sent_payloads[0]["response_format"]["schema"]["properties"]
