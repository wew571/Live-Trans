import os
from pathlib import Path
import subprocess
import sys
import venv


def _project_setup_python(root: Path) -> Path | None:
    """Find a project environment that can install OpenCV outside the current site-packages."""
    managed = root / "models" / "setup-python"
    current = Path(sys.prefix).resolve()
    if current == managed.resolve():
        return None

    executable = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    project = root / ".venv"
    project_python = project / executable
    if current != project.resolve() and (project / "pyvenv.cfg").is_file() and project_python.is_file():
        return project_python

    python = managed / executable
    if not (managed / "pyvenv.cfg").is_file() or not python.is_file():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(managed)
    return python


def _run_child(command: list[str], root: Path) -> int:
    if not (root / "app-version.txt").is_file():
        return subprocess.call(command, cwd=root)
    from core.app_update import LAUNCHER_PIDS

    previous = os.environ.get(LAUNCHER_PIDS)
    launcher_pids = f"{previous},{os.getpid()}" if previous else str(os.getpid())
    return subprocess.call(command, cwd=root, env=os.environ | {LAUNCHER_PIDS: launcher_pids})


def _python_isolation_flags() -> list[str]:
    flags = []
    if sys.flags.ignore_environment:
        flags.append("-E")
    if sys.flags.no_user_site:
        flags.append("-s")
    return flags


def _launch_application(root: Path) -> int:
    # A fresh interpreter processes .pth files added during setup (for example pywin32).
    return _run_child(
        [
            sys.executable,
            *_python_isolation_flags(),
            "-c",
            "from frontend.ui import ControlPanel; ControlPanel().mainloop()",
        ],
        root,
    )


def main() -> int:
    from core.setup.setup_libraries import opencv_install_conflicts
    try:
        from core.setup.setup_libraries import site_packages_writable
    except ImportError:
        site_packages_writable = lambda: True

    root = Path(__file__).resolve().parent
    if (opencv_install_conflicts() or not site_packages_writable()) and (
        python := _project_setup_python(root)
    ) is not None:
        return _run_child([str(python), *_python_isolation_flags(), str(root / "main.py")], root)

    from core.setup.setup_catalog import build_setup_catalog
    from frontend.setup.model_manager import run_model_manager

    if not run_model_manager(build_setup_catalog(root), startup=True):
        return 0
    return _launch_application(root)


if __name__ == "__main__":
    raise SystemExit(main())
