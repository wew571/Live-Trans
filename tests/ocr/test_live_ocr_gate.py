import numpy as np

from core.ocr import live_ocr_gate
from core.ocr.live_ocr_gate import CropOcrGate, TextStrokeSignature


def frame(value=0, shape=(8, 8, 3)):
    return np.full(shape, value, dtype=np.uint8)


def test_startup_retries_until_successful_commit_and_ignores_unchanged():
    gate = CropOcrGate()
    image = frame()
    assert gate.observe(image, 0.0)
    assert gate.observe(image, 0.01)
    gate.mark_recognized(image)
    assert not gate.observe(image, 0.02)
    image[:] = 80  # committed frame must be copied
    assert not gate.observe(frame(), 0.03)


def test_small_glyph_change_waits_for_next_stable_sample():
    gate = CropOcrGate()
    original = frame(shape=(80, 100, 3))
    gate.mark_recognized(original)
    changed = original.copy()
    changed[37:39, 53:55] = 255
    assert not gate.observe(changed, 0.0)
    assert gate.observe(changed, 0.01)
    assert gate.observe(changed, 0.02)
    gate.mark_recognized(changed)
    assert not gate.observe(changed, 0.03)


def test_noise_is_ignored_but_tiny_frame_change_is_detected():
    gate = CropOcrGate()
    original = frame(100, (1, 1, 3))
    gate.mark_recognized(original)
    assert not gate.observe(frame(103, (1, 1, 3)), 0.0)
    changed = frame(130, (1, 1, 3))
    assert not gate.observe(changed, 0.01)
    assert gate.observe(changed, 0.02)


def test_continuous_motion_has_bounded_wait():
    gate = CropOcrGate()
    gate.mark_recognized(frame())
    assert not gate.observe(frame(30), 1.0)
    assert not gate.observe(frame(60), 1.04)
    assert not gate.observe(frame(90), 1.08)
    assert gate.observe(frame(120), 1.13)


def test_transient_return_to_reference_resets_deadline():
    gate = CropOcrGate()
    gate.mark_recognized(frame())
    assert not gate.observe(frame(30), 0.0)
    assert not gate.observe(frame(), 0.10)
    assert not gate.observe(frame(), 0.23)
    assert not gate.observe(frame(60), 0.30)
    assert not gate.observe(frame(90), 0.32)
    assert gate.observe(frame(120), 0.43)


def test_shape_change_is_a_meaningful_change():
    gate = CropOcrGate()
    gate.mark_recognized(frame())
    changed = frame(shape=(9, 8, 3))
    assert not gate.observe(changed, 0.0)
    assert gate.observe(changed, 0.01)


def test_waiting_for_sample_tracks_uncommitted_candidate():
    gate = CropOcrGate()
    gate.mark_recognized(frame())
    assert not gate.waiting_for_sample
    assert not gate.observe(frame(30), 0.0)
    assert gate.waiting_for_sample
    assert gate.observe(frame(30), 0.01)
    assert gate.waiting_for_sample
    gate.mark_recognized(frame(30))
    assert not gate.waiting_for_sample


def test_alternating_reference_and_changed_samples_do_not_starve():
    gate = CropOcrGate()
    gate.mark_recognized(frame())
    assert not gate.observe(frame(30), 0.0)
    assert not gate.observe(frame(), 0.04)
    assert not gate.observe(frame(30), 0.08)
    assert not gate.observe(frame(), 0.10)
    assert gate.observe(frame(30), 0.13)


def test_uniform_small_change_triggers_but_local_low_noise_does_not():
    gate = CropOcrGate()
    original = frame(1, (2, 3, 3))
    gate.mark_recognized(original)
    noisy = original.copy()
    noisy[0, 0] = 2
    assert not gate.observe(noisy, 0.0)
    changed = frame(2, (2, 3, 3))
    assert not gate.observe(changed, 0.01)
    assert gate.observe(changed, 0.02)


def test_one_changed_frame_in_three_keeps_original_deadline():
    gate = CropOcrGate()
    gate.mark_recognized(frame())
    assert not gate.observe(frame(30), 0.00)
    assert not gate.observe(frame(), 0.03)
    assert not gate.observe(frame(), 0.06)
    assert not gate.observe(frame(30), 0.09)
    assert not gate.observe(frame(), 0.12)
    assert not gate.observe(frame(), 0.15)
    assert gate.observe(frame(30), 0.18)


def test_cancel_candidate_discards_pending_change_and_keeps_recognized():
    gate = CropOcrGate()
    gate.mark_recognized(frame(10))
    assert not gate.observe(frame(30), 0.0)
    assert gate.observe(frame(30), 0.01)
    assert gate.waiting_for_sample
    assert gate._ready

    gate.cancel_candidate()
    assert not gate.waiting_for_sample
    assert not gate._ready
    assert not gate.observe(frame(10), 0.02)
    assert not gate.observe(frame(30), 0.03)
    assert gate.waiting_for_sample
    assert gate.observe(frame(30), 0.04)


def _render_dialogue_strip(
    *,
    phase: int = 0,
    dx: int = 0,
    dy: int = 0,
    draw_glyphs: bool = True,
    shape: tuple[int, int, int] = (96, 320, 3),
) -> np.ndarray:
    """Render high-motion diagonal background stripes with optional outlined glyphs."""
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    wave = np.sin((xx + yy + phase) * (2.0 * np.pi / 24.0))
    base = (120.0 + 90.0 * wave).astype(np.uint8)
    img = np.stack((base, np.clip(base.astype(np.int16) + 12, 0, 255).astype(np.uint8), base), axis=2)

    if draw_glyphs:
        for idx in range(8):
            gx = 26 + idx * 32 + dx
            gy = 30 + dy
            # 1px dark outline around stems and bars
            img[gy - 1:gy + 25, gx - 1:gx + 4] = 10
            img[gy - 1:gy + 25, gx + 15:gx + 20] = 10
            img[gy - 1:gy + 4, gx - 1:gx + 20] = 10
            img[gy + 10:gy + 15, gx - 1:gx + 20] = 10
            # Crisp bright glyph strokes
            img[gy:gy + 24, gx:gx + 3] = 250
            img[gy:gy + 24, gx + 16:gx + 19] = 250
            img[gy:gy + 3, gx:gx + 19] = 250
            img[gy + 11:gy + 14, gx:gx + 19] = 250
    return img


def test_text_stroke_signature_ignores_moving_background_and_camera_shake():
    assert "cv2" not in vars(live_ocr_gate)

    box = (25, 29, 278, 56)  # Tight around glyphs so ±2 px shake crosses box borders.
    reference = _render_dialogue_strip(phase=0, dx=0, dy=0, draw_glyphs=True)
    sig = TextStrokeSignature.from_boxes(reference, [box])
    assert sig is not None

    shakes = [(-2, -2), (2, -1), (-1, 2), (2, 2), (0, -2), (-2, 1)]
    for step, (dx, dy) in enumerate(shakes, start=1):
        animated = _render_dialogue_strip(phase=step * 9, dx=dx, dy=dy, draw_glyphs=True)
        mean_diff = float(np.abs(reference.astype(np.int16) - animated.astype(np.int16)).mean())
        assert mean_diff > 40.0
        assert sig.recall(animated) >= 0.80
        assert sig.should_cancel(animated, step * 0.10) is False


def test_single_flash_frame_does_not_cancel_inflight_translation():
    box = (25, 29, 278, 56)
    normal = _render_dialogue_strip(phase=0, draw_glyphs=True)
    flash = np.full_like(normal, 255)
    absent = _render_dialogue_strip(phase=11, draw_glyphs=False)

    sig = TextStrokeSignature.from_boxes(normal, [box])
    assert sig is not None

    # 1 all-white flash frame at t = 0.10 does not cancel.
    assert sig.should_cancel(flash, 0.10) is False
    # Normal glyph frame at t = 0.20 resets miss counter.
    assert sig.should_cancel(normal, 0.20) is False
    # Another single flash at t = 0.30 still returns False.
    assert sig.should_cancel(flash, 0.30) is False
    # Sub-interval check (< 0.08s) is throttled without incrementing misses.
    assert sig.should_cancel(absent, 0.34) is False

    # Normal frame resets counter; two consecutive glyph-absent checks return True.
    sig_pair = TextStrokeSignature.from_boxes(normal, [box])
    assert sig_pair is not None
    assert sig_pair.should_cancel(absent, 0.40) is False
    assert sig_pair.should_cancel(absent, 0.50) is True


def test_text_stroke_signature_edge_cases_and_shape_mismatch():
    normal = _render_dialogue_strip(phase=0, draw_glyphs=True)
    assert TextStrokeSignature.from_boxes(normal, []) is None
    assert TextStrokeSignature.from_boxes(normal[:, :, 0], [(25, 29, 278, 56)]) is None
    assert TextStrokeSignature.from_boxes(normal[:, :, :2], [(25, 29, 278, 56)]) is None
    assert TextStrokeSignature.from_boxes(np.full_like(normal, 80), [(25, 29, 278, 56)]) is None
    assert TextStrokeSignature.from_boxes(np.full_like(normal, 80), [(25, 29, 278, 56)], min_stroke_pixels=0) is None
    assert TextStrokeSignature.from_boxes(normal, [(10, 10, 11, 50)]) is None

    sig = TextStrokeSignature.from_boxes(normal, [(25, 29, 278, 56)])
    assert sig is not None
    resized = np.zeros((80, 300, 3), dtype=np.uint8)
    assert sig.recall(resized) == 0.0
    assert sig.should_cancel(resized, 0.10) is True


def test_crop_ocr_gate_stroke_edge_fast_settles_over_moving_background():
    assert "cv2" not in vars(live_ocr_gate)
    gate = CropOcrGate(max_wait=0.12)
    empty_bg = _render_dialogue_strip(phase=0, draw_glyphs=False)
    gate.mark_recognized(empty_bg)

    # New dialogue appears at t=0.0 over moving background (phase=3), then same static text
    # at t=0.03 over moved background (phase=12): settles immediately at 30ms instead of 120ms!
    frame1 = _render_dialogue_strip(phase=3, draw_glyphs=True)
    frame2 = _render_dialogue_strip(phase=12, draw_glyphs=True)
    assert gate._different(frame1, frame2) is True
    assert gate.observe(frame1, 0.00) is False
    assert gate.observe(frame2, 0.03) is True

    # Once recognized, moving background behind unchanged text must NOT fast-trigger at 30ms!
    gate.mark_recognized(frame2)
    frame3 = _render_dialogue_strip(phase=18, draw_glyphs=True)
    frame4 = _render_dialogue_strip(phase=21, draw_glyphs=True)
    assert gate.observe(frame3, 0.10) is False
    assert gate.observe(frame4, 0.13) is False

    # Typewriter effect (adding a new character) must NOT settle early!
    gate_type = CropOcrGate(max_wait=0.12)
    gate_type.mark_recognized(empty_bg)
    partial = frame1.copy()
    partial[28:58, 250:] = empty_bg[28:58, 250:]
    assert gate_type.observe(partial, 0.00) is False
    assert gate_type.observe(frame1, 0.03) is False
    assert gate_type.observe(frame2, 0.06) is True
