from pathlib import Path

APP_NAME = "Live Trans"
APP_VERSION = "0.1.6"
ASSETS_DIR = Path(__file__).resolve().parents[1] / "frontend" / "assets"
APP_ICON_PATH = ASSETS_DIR / "live-trans.ico"


def config_dir(root: Path) -> Path:
    return root / "config"
