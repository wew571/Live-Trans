"""Windows-only standalone benchmark. See README.md for commands and input details."""
import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def load_gate():
    # Each variant gets private globals. No app modules are patched.
    path = ROOT / "core/ocr/live_ocr_gate.py"
    spec = importlib.util.spec_from_file_location("bench_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = load_gate()
baseline._native = None
native = load_gate()
if native._native is None:
    raise RuntimeError("Build native/ocr_gate/build.ps1 before running the benchmark")
edge = native._stroke_edge_mask
similarity = native._stroke_similarity
mask_only = load_gate()
mask_only._stroke_similarity = baseline._stroke_similarity
mask_only.CropOcrGate._different = baseline.CropOcrGate._different
mask_diff = load_gate()
mask_diff._stroke_similarity = baseline._stroke_similarity
variants = {"numpy": baseline, "rust_mask": mask_only, "rust_pair": mask_diff, "rust_all": native}


def check_kernels():
    rng = np.random.default_rng(3050)
    checks = 0
    for h, w in [(1, 1), (2, 2), (2, 37), (57, 2), (33, 63), (65, 64), (128, 257)]:
        frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        for a in [frame, frame[:, ::-1], frame[::2, ::2], np.zeros_like(frame)]:
            for threshold in [0, 1, 8, 40, 64, 255]:
                ref = baseline.CropOcrGate(noise_threshold=threshold)
                trial = native.CropOcrGate(noise_threshold=threshold)
                expected = baseline._stroke_edge_mask(a, threshold)
                actual = edge(a, threshold)
                np.testing.assert_array_equal(actual, expected, strict=True)
                checks += 1
                for b in [a.copy(), a ^ 1, a ^ 8, a ^ 9, a[::-1]]:
                    assert ref._different(a, b) == trial._different(a, b)
                    other = baseline._stroke_edge_mask(b, threshold)
                    assert similarity(actual, other) == baseline._stroke_similarity(expected, other)
                    checks += 2
    return checks


def inputs(image):
    first = image.copy()
    cv2.putText(first, "The train leaves at six. Are you ready?", (60, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 0, 0), 6)
    cv2.putText(first, "The train leaves at six. Are you ready?", (60, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 2)
    moving = first.copy()
    moving[180:200, 190:220] ^= 31
    noise = image.copy()
    noise[::3, ::3, 0] ^= 1
    return first, moving, noise


def checks_for_sequence(frames):
    results = []
    for module in variants.values():
        gate = module.CropOcrGate()
        states = []
        for i, frame in enumerate(frames):
            ready = gate.observe(frame, i / 60)
            states.append((ready, gate.waiting_for_sample))
            if ready:
                gate.mark_recognized(frame)
        results.append(states)
    assert all(states == results[0] for states in results)
    return len(frames)


def measure(calls, prepare, rounds, samples):
    rng = random.Random(3050)
    timings = {name: [] for name in calls}
    names = list(calls)
    for _ in range(rounds):
        for name in names:
            timings[name].append([])
        for i in range(samples + 5):
            rng.shuffle(names)
            for name in names:
                prepare(name)
                call = calls[name]
                start = time.perf_counter_ns()
                value = call()
                elapsed = time.perf_counter_ns() - start
                del value
                if i >= 5:
                    timings[name][-1].append(elapsed)
    return timings


def report(label, timings):
    summary = []
    for name, batches in timings.items():
        values = sorted(t for batch in batches for t in batch)
        p50, p95 = [values[math.ceil(len(values) * p) - 1] / 1e6 for p in (0.5, 0.95)]
        summary.append(f"{name} {p50:.3f}/{p95:.3f}")
    print(label, *summary, flush=True)


def run(image, args):
    first, moving, noise = inputs(image)
    frames = [image, image, noise, image, first, moving, moving, image, image]
    print("Gate states checked per variant:", checks_for_sequence(frames))
    gates = {name: module.CropOcrGate() for name, module in variants.items()}
    left = baseline._stroke_edge_mask(first, 64)
    right = baseline._stroke_edge_mask(moving, 64)
    np.testing.assert_array_equal(edge(first, 64), left)
    assert similarity(left, right) == baseline._stroke_similarity(left, right)
    results = {}

    def record(label, calls, prepare=lambda name: None):
        results[label] = measure(calls, prepare, args.rounds, args.samples)
        report(label, results[label])

    record("mask", {"numpy": lambda: baseline._stroke_edge_mask(first, 64),
                    "rust": lambda: edge(first, 64)})
    record("similarity", {"numpy": lambda: baseline._stroke_similarity(left, right),
                          "rust": lambda: similarity(left, right)})
    for label, other in [("equal", image.copy()), ("change", first), ("noise", noise)]:
        record("diff_" + label, {name: lambda g=gates[name]: g._different(image, other)
                                 for name in ("numpy", "rust_all")})

    def prepare(name):
        gate = gates[name]
        gate.mark_recognized(image)
        if gate.observe(first, 0):
            raise RuntimeError("Expected a new pending frame")

    for label, other in [("stable", first), ("motion", moving)]:
        record(label, {name: lambda g=gate: g.observe(other, 0.016)
                       for name, gate in gates.items()}, prepare)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=ROOT / "outputs/stella_current_dialogue.png")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--out", type=Path, default=HERE / "target/timings.json")
    args = parser.parse_args()
    if not __debug__ or args.samples < 1 or args.rounds < 1:
        parser.error("Use Python without -O and positive sample counts")
    print("Kernel comparisons:", check_kernels())
    source = args.image.read_bytes()
    full = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)[:1080, :1920].copy()
    if full.shape != (1080, 1920, 3):
        parser.error("Expected at least 1920x1080")
    data = {"image_sha256": hashlib.sha256(source).hexdigest(), "numpy": np.__version__,
            "opencv": cv2.__version__, "unit": "ns", "warmup": 5}
    for label, frame in [("crop", full[740:980, 320:1600].copy()), ("full", full)]:
        print(label, frame.shape)
        data[label] = run(frame, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
