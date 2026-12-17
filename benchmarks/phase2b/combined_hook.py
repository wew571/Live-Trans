"""Compare real translation results and latency with both OCR caches enabled."""
import sys
from contextlib import nullcontext
from unittest.mock import patch
from combined import baseline
import hook_trial
from hook_replay import PAIRS, replay
from support import COLUMNS, LiveModelClient, OCRSettings, stats, table


def main(recheck):
    old = baseline()
    rows = []
    for flow in ("pivot", "direct"):
        settings = OCRSettings(flow=flow, history_turns=0, qwen_temperature=0.0, qwen_context=3000,
                               qwen_backend="vulkan", qwen_quant="Q4_K_M", qwen_speculative="eagle3_v3")
        client = LiveModelClient(ocr_settings=settings)
        try:
            modes = ("single", "burst", "dual")
            if recheck:
                modes = ("single",) if flow == "pivot" else ("burst",)
            for mode in modes:
                sides = [[], []]
                for i, lines in enumerate(PAIRS[:2] + PAIRS[2:] * (8 if recheck else 2)):
                    first = (i + max(0, i-2)//10) % 2
                    for j in (first, 1-first):
                        with nullcontext() if j else patch.object(hook_trial, "h", old):
                            result = replay(client, flow == "direct", mode, lines, cache=True, detection=True)
                        sides[j].append(result)
                    for key in ("output", "calls", "retries", "cache", "ignored"):
                        assert sides[0][-1][key] == sides[1][-1][key], (flow, mode, i, key)
                if flow == "direct":
                    assert client.last_qwen_engine == "cpp-eagle3"
                for metric in ("total", "first"):
                    pair = [[r[metric] for r in side[2:] if r[metric] is not None] for side in sides]
                    if not any(pair):
                        continue
                    assert len(pair[0]) == len(pair[1])
                    row = [flow, mode, metric, len(pair[0]), sum(r["calls"] for r in sides[0][2:]),
                           sum(r["retries"] for r in sides[0][2:]), *stats(pair)]
                    print(row, flush=True)
                    rows.append(row)
                table("combined-recheck.csv" if recheck else "combined-hook.csv", "flow mode metric n calls retries " + COLUMNS, rows)
        finally:
            client.close()


if __name__ == "__main__":
    main("--recheck" in sys.argv)
