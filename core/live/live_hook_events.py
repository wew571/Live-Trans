"""Normalize untrusted hook evidence before selecting streams or replaying text."""

from core.live.live_hook_widgets import widget_meta


def normalize_hook_event(event, pid):
    stream = event.get("stream", event.get("hook"))
    if event.get("pid") != pid or not isinstance(stream, str) or not stream.strip():
        return None
    result = {k: v for k, v in event.items() if not k.startswith("_")}
    result["stream"] = stream
    source = widget_meta(event)
    if source and source["op"] == "clear":
        return {"pid": pid, "stream": stream, "source": source}
    if not source:
        # Some old adapters send an unusable ID along with valid plain text.
        raw = result.pop("source", None)
        if isinstance(raw, dict) and raw.get("op", "update") != "update":
            return None
    if not isinstance(event.get("text"), str) or not event["text"].strip():
        return None
    if not isinstance(result.get("raw_text"), str):
        result["raw_text"] = event["text"]
    meta = event.get("turn", {})
    if not isinstance(meta, dict):
        return None
    meta = dict(meta)
    if "partial" in meta and type(meta["partial"]) is not bool:
        return None
    states = [obj["completeness"] for obj in (event, meta) if "completeness" in obj]
    if meta.get("partial") is True:
        states.append("partial")
    if any(state not in ("full", "partial", "unknown") for state in states):
        return None
    # No signal means a legacy adapter. Explicit uncertainty never becomes legacy.
    if states:
        state = "partial" if "partial" in states else "unknown" if "unknown" in states else "full"
        meta["completeness"] = state
        meta["partial"] = state != "full"
    if meta or "turn" in event:
        result["turn"] = meta
    return result
