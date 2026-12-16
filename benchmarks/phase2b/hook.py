"""Use the 2A translation harness with P6.4 on both sides. Only P6.2 varies."""
from contextlib import nullcontext
import sys
from unittest.mock import patch
from matching import trial
import hook_replay as harness

replay = harness.replay


def compare(client, direct, mode, lines, variant):
    with trial() if variant else nullcontext():
        return replay(client, direct, mode, lines, cache=True)


if __name__ == "__main__":
    with patch.object(harness, "replay", compare), patch.object(sys, "argv", [__file__, "--integrated"]):
        harness.main()
