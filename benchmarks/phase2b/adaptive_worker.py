"""Private worker entry point. Reuse 2A timers with our own compression policy."""
import os
import runpy
from support import HERE, cv2
from codec import adaptive

if __name__ == "__main__":
    if os.environ["A2_CODEC"] == "default":
        cv2.imencode = adaptive(cv2.imencode)
    os.environ["A2_CODEC"] = "base"
    runpy.run_path(str(HERE.parent / "phase2a/vision_worker.py"), run_name="__main__")
