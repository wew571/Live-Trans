"""Run from the repo root with Python 3.12. Each mode gets its own process."""
import hashlib
import json
import sys
from pathlib import Path
from threading import Event
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.translation.live_qwen import (
    QwenTranslator, QwenCancelledError, QwenOutputError, _llama_cpu_threads,
)
from native import Native

RT = ROOT / "models/live-qwen-runtime/b13024-vulkan"
OUT = ROOT / "outputs/native7"
MODEL = ROOT / "model/Qwen3.5-4B-Q4_K_M.gguf"
DRAFT = ROOT / "model/Qwen3.5-4B-Eagle3-Live-Trans-v3-Q4_K_M.gguf"
CTX = 3000
SAMPLES = """Are you ready to leave?
今日はいい天気ですね。
We should go home now.
明日は学校に行きます。
Where did you find this book?
もう少し待ってください。
The train leaves at six.
彼女は昨日ここに来ました。
I forgot my umbrella.
一緒に映画を見ましょう。
Please open the window.
駅まで歩いて行きます。
There are three keys on the table.
今日は雨が降っています。
I will be back tomorrow.
私の名前は田中です。
This door is locked.
お腹が空きました。
The sky is so beautiful.
友達と公園で会います。
Can you hear my voice?
時間がありません。
We have to hurry.""".splitlines()

LONG = SAMPLES[:3] + [
    "昨日、田中さんから借りた本はまだ返していないから、明日の朝、学校に着いたらすぐに返すつもりです。",
    "昨日、田中さんから借りた本はもう返したから、明日の朝、学校に持っていく必要はありません。",
    "集合時間は午後三時じゃなくて午後四時です。駅の北口で待っていてください。",
    "集合時間は午後四時じゃなくて午後三時です。駅の北口で待っていてください。",
    "I promised Mia I would wait by the old bridge until midnight, even if the last train left without me.",
    "I never promised Mia I would wait by the old bridge until midnight, even if the last train left without me.",
    "If you find the missing key, leave it in room 307 and tell Anna that the two children are safe.",
    "If you find the missing key, leave it in room 370 and tell Anna that the two children are safe.",
]


def ms():
    return perf_counter() * 1000


class Server(QwenTranslator):
    def _request_stream(self, endpoint, payload, **kwargs):
        self.payload = payload
        self.sent = ms()
        return super()._request_stream(endpoint, payload, **kwargs)

    def tokens(self, payload):
        prompt = self._request("/apply-template", payload)["prompt"]
        return self._request("/tokenize", dict(content=prompt, add_special=True, parse_special=True))["tokens"]


def translate(q, source, callback, cancel=None):
    return q.translate_contextual(source, role="dialogue", rules="", speaker="", history=(),
                                  on_delta=callback, cancel_event=cancel)


def run(mode, label):
    eagle = mode in ("eagle", "combined")
    cls = {"native": Native, "combined": Native, "http": Server, "eagle": Server}[mode]
    start = ms()
    q = cls(MODEL, RT / "llama-server.exe", CTX, temperature=0, backend="vulkan",
            speculative="eagle3_v3" if eagle else "none", eagle3_v3_path=DRAFT)
    rows = []
    payloads = []
    try:
        q._start()
        cold = ms() - start
        assert q.active_speculative == eagle and q.active_backend == "vulkan"
        for i, text in enumerate(LONG if label == "long" else SAMPLES):
            times = []
            begin = ms()
            answer = translate(q, text, lambda _: times.append(ms()))
            total = ms() - begin
            payloads.append(q.payload)
            rows.append(dict(index=i, answer=answer, ttft=times[0]-begin, total=total,
                             prepare=q.sent-begin, **q.last_timings))
            print(i, round(total), answer, q.last_timings if i == 0 else "", flush=True)
        probes = []
        if eagle:
            assert sum(row.get("draft_n_accepted", 0) for row in rows) > 0
        if cls is Server:
            for _ in range(20):
                begin = ms()
                q._request("/health")
                probes.append(ms()-begin)
        for row, payload in zip(rows, payloads):
            ids = q.tokens(payload)
            row["ids"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            row["input"] = len(ids)
        event = Event()
        try:
            translate(q, SAMPLES[0], lambda _: event.set(), event)
            raise AssertionError("cancel ignored")
        except QwenCancelledError:
            assert event.is_set()
        try:
            q._translate(SAMPLES[0], max_tokens=1, on_delta=lambda _: None)
            raise AssertionError("accepted truncated result")
        except QwenOutputError:
            pass
        assert translate(q, SAMPLES[0], lambda _: None) == rows[0]["answer"]
        result = dict(mode=mode, startup=cold, health=probes, threads=_llama_cpu_threads(), rows=rows)
        (OUT / f"{mode}-{label}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf8")
    finally:
        q.close()


if __name__ == "__main__":
    run(*sys.argv[1:])
