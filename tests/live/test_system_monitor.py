"""Tests for zero-dependency Windows system telemetry."""

from core.live.system_monitor import SystemMonitor, SystemSnapshot


def test_system_monitor_computes_cpu_delta_ram_and_gpu():
    cpu_ticks = iter([
        (100, 200, 100),  # initial baseline in __init__
        (150, 300, 200),  # delta: idle=50, kernel=100, user=100 -> total=200, busy=150 -> 75%
        (250, 400, 200),  # delta: idle=100, kernel=100, user=0 -> total=100, busy=0 -> 0%
    ])
    monitor = SystemMonitor(
        cpu_times_reader=lambda: next(cpu_ticks),
        ram_reader=lambda: (12.0, 20.0),
        gpu_reader=lambda: (64.0, 4.5, 6.0, 75.0),
    )
    snap1 = monitor.sample()
    assert snap1 == SystemSnapshot(
        cpu_percent=75.0,
        ram_used_gb=12.0,
        ram_total_gb=20.0,
        ram_percent=60.0,
        gpu_percent=64.0,
        vram_used_gb=4.5,
        vram_total_gb=6.0,
        vram_percent=75.0,
    )
    snap2 = monitor.sample()
    assert snap2.cpu_percent == 0.0
    monitor.close()


def test_system_monitor_handles_missing_gpu_and_reader_errors():
    monitor = SystemMonitor(
        cpu_times_reader=lambda: None,
        ram_reader=lambda: (_ for _ in ()).throw(OSError("boom")),
        gpu_reader=lambda: (None, None, None, None),
    )
    snap = monitor.sample()
    assert snap == SystemSnapshot()
    monitor.close()
