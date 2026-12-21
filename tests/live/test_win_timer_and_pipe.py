"""Regression coverage for Wave 1: adaptive PeekNamedPipe stream, scoped 1ms timer, and RGBa premultiply."""

from __future__ import annotations

import os
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from core.live import win_timer
from core.translation.live_inference_worker import _WindowsPipeStream, _pipe_input_stream
from core.translation.live_models import read_packet, write_packet
from frontend.live.live_overlay import _premultiply_bgra


def test_windows_pipe_stream_reads_packets_and_aborts_blocking_read_on_cancel():
    r_fd, w_fd = os.pipe()
    stop = Event()
    r_raw = os.fdopen(r_fd, "rb", buffering=0)
    w_raw = os.fdopen(w_fd, "wb", buffering=0)
    stream = _pipe_input_stream(r_raw, stop)
    if os.name == "nt":
        assert isinstance(stream, _WindowsPipeStream)

    received: list[dict] = []
    started = Event()
    exited = Event()

    def reader() -> None:
        bind = getattr(stream, "bind_current_thread", None)
        if callable(bind):
            bind()
        try:
            started.set()
            while (pkt := read_packet(stream)) is not None:
                received.append(pkt[0])
        finally:
            close_th = getattr(stream, "close_thread_handle", None)
            if callable(close_th):
                close_th()
            exited.set()

    thread = Thread(target=reader, daemon=True)
    thread.start()
    try:
        assert started.wait(timeout=1.0)
        write_packet(w_raw, {"hello": "world", "n": 42})
        deadline = perf_counter() + 1.0
        while not received and perf_counter() < deadline:
            pass
        assert received == [{"hello": "world", "n": 42}]

        # Now reader is waiting on empty pipe with writer STILL OPEN; cancel() must exit promptly.
        if os.name == "nt":
            t0 = perf_counter()
            stream.cancel()
            assert exited.wait(timeout=0.5), "cancel() did not stop _WindowsPipeStream"
            assert (perf_counter() - t0) < 0.2
        else:
            w_raw.close()
            assert exited.wait(timeout=0.5)
    finally:
        with pytest.raises(Exception) if False else _nullcontext():
            pass
        try:
            w_raw.close()
        except OSError:
            pass
        try:
            r_raw.close()
        except OSError:
            pass
        thread.join(timeout=0.5)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def test_high_res_timer_lease_refcounts_and_honors_disable_env(monkeypatch):
    calls: list[tuple[str, int]] = []
    fake_winmm = SimpleNamespace(
        timeBeginPeriod=lambda ms: (calls.append(("begin", ms)) or 0),
        timeEndPeriod=lambda ms: (calls.append(("end", ms)) or 0),
    )
    win_timer._cleanup_all()
    monkeypatch.setattr(win_timer, "_WINMM", fake_winmm)
    monkeypatch.delenv("LIVE_WIN_HIRES_TIMER", raising=False)

    lease1 = win_timer.HighResTimerLease()
    lease2 = win_timer.HighResTimerLease()
    assert lease1.acquire() is True
    assert lease1.acquire() is True  # idempotent
    assert lease2.acquire() is True
    assert win_timer.active_lease_count() == 2
    assert calls == [("begin", 1)]

    lease1.release()
    lease1.release()  # idempotent
    assert win_timer.active_lease_count() == 1
    assert calls == [("begin", 1)]

    lease2.release()
    assert win_timer.active_lease_count() == 0
    assert calls == [("begin", 1), ("end", 1)]

    monkeypatch.setenv("LIVE_WIN_HIRES_TIMER", "0")
    assert lease1.acquire() is False
    assert win_timer.active_lease_count() == 0


def test_premultiply_bgra_matches_exact_rounding_and_is_writable():
    c = np.arange(256, dtype=np.uint8)[:, None].repeat(256, axis=1)
    a = np.arange(256, dtype=np.uint8)[None, :].repeat(256, axis=0)
    rgba = np.stack([c, (255 - c), (c // 2), a], axis=-1)
    expected = np.empty_like(rgba)
    alpha16 = rgba[:, :, 3:4].astype(np.uint16)
    expected[:, :, :3] = ((rgba[:, :, 2::-1].astype(np.uint16) * alpha16 + 127) // 255).astype(np.uint8)
    expected[:, :, 3] = rgba[:, :, 3]

    actual = _premultiply_bgra(Image.fromarray(rgba, "RGBA"))
    assert actual.shape == (256, 256, 4)
    assert actual.dtype == np.uint8
    assert actual.flags.writeable
    assert np.array_equal(actual, expected)
