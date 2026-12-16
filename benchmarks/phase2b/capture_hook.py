"""Quality parity with the real translator and deterministic detection/recognition fixtures."""
from support import LiveModelClient, OCRSettings, table
from hook_replay import PAIRS, replay


def main():
    rows = []
    for flow in ("pivot", "direct"):
        settings = OCRSettings(flow=flow, history_turns=0, qwen_temperature=0.0, qwen_context=3000,
                               qwen_backend="vulkan", qwen_quant="Q4_K_M", qwen_speculative="eagle3_v3")
        client = LiveModelClient(ocr_settings=settings)
        try:
            for mode in ("single", "burst", "dual"):
                calls = retries = 0
                partials = [0, 0]
                for i, lines in enumerate(PAIRS):
                    pair = {}
                    for j in (i % 2, 1 - i % 2):
                        pair[j] = replay(client, flow == "direct", mode, lines, cache=True, detection=j)
                        partials[j] += pair[j]["first"] is not None
                    for key in ("output", "calls", "retries", "cache", "ignored"):
                        assert pair[0][key] == pair[1][key], (flow, mode, i, key)
                    calls += pair[0]["calls"]
                    retries += pair[0]["retries"]
                if flow == "direct":
                    assert client.last_qwen_engine == "cpp-eagle3"
                row = [flow, mode, len(PAIRS), calls, retries, *partials]
                print(row, flush=True)
                rows.append(row)
        finally:
            client.close()
    table("capture-hook.csv", "flow mode matched calls_each retries_each partials_base partials_trial", rows)


if __name__ == "__main__":
    main()
