import numpy as np

from core.ocr.live_ocr_gate import CropOcrGate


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
