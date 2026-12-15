from core.live.system_monitor import SystemSnapshot
from frontend.performance_window import PerformanceHistory, format_latency, latency_color, metric_color, percentile


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_history_keeps_only_the_rolling_window_and_filters_by_range():
    clock = Clock()
    history = PerformanceHistory(max_age_s=900.0, clock=clock)
    history.add_system(SystemSnapshot(cpu_percent=10.0))
    history.add_translation(30.0, 500.0, "OCR")
    clock.now += 120.0
    history.add_system(SystemSnapshot(cpu_percent=50.0))
    history.add_translation(None, 140.0, "Text Hook")

    assert [s.snapshot.cpu_percent for s in history.system_since(60)] == [50.0]
    assert [s.source for s in history.translations_since(300)] == ["OCR", "Text Hook"]
    assert history.latest_system().cpu_percent == 50.0
    assert [s.source for s in history.recent_translations(1)] == ["Text Hook"]

    clock.now += 901.0
    history.add_system(SystemSnapshot(cpu_percent=5.0))
    assert len(history.system_since(10_000)) == 1
    assert history.translations_since(10_000) == []


def test_history_ignores_translations_without_any_metric():
    history = PerformanceHistory(clock=Clock())
    history.add_translation(None, None, "OCR")
    assert history.latest_translation() is None


def test_summary_uses_nearest_rank_percentiles_and_skips_missing_tps():
    history = PerformanceHistory(clock=Clock())
    for tps, lat in ((20.0, 100.0), (40.0, 200.0), (None, 300.0), (30.0, 4000.0)):
        history.add_translation(tps, lat, "OCR")
    summary = history.summary(60)
    assert summary.count == 4
    assert summary.tps_avg == 30.0
    assert summary.tps_min == 20.0
    assert summary.latency_p50 == 200.0
    assert summary.latency_p95 == 4000.0
    assert history.summary(60).count == 4
    assert PerformanceHistory(clock=Clock()).summary(60).latency_p95 is None


def test_percentile_and_shared_thresholds():
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0
    assert metric_color(None) == "#585b70"
    assert (metric_color(69.9), metric_color(70.0), metric_color(85.0)) == ("#a6e3a1", "#f9e2af", "#f38ba8")
    assert (latency_color(799.0), latency_color(800.0), latency_color(2000.0)) == ("#a6e3a1", "#f9e2af", "#f38ba8")
    assert (format_latency(None), format_latency(731.0), format_latency(1450.0)) == ("— ms", "731ms", "1.45s")
