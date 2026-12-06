import builtins
import importlib
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_importing_setup_entrypoint_works_without_site_packages():
    script = dedent("""
        from pathlib import Path
        import main
        from core.setup.setup_catalog import build_setup_catalog
        from frontend.setup.model_manager import run_model_manager
        from frontend.setup.setup_window import _scan

        root = Path.cwd()
        result = _scan(build_setup_catalog(root).required)
        assert any(item.category == 'library' for item in result.missing)
        assert not result.errors, result.errors
    """)
    result = subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("ready", [False, True])
def test_main_only_loads_control_panel_when_setup_succeeds(monkeypatch, ready):
    main = importlib.import_module("main")
    events = []
    catalog = object()
    modules = {
        "core.setup.setup_libraries": SimpleNamespace(opencv_install_conflicts=lambda: []),
        "core.setup.setup_catalog": SimpleNamespace(build_setup_catalog=lambda path: catalog),
        "frontend.setup.model_manager": SimpleNamespace(
            run_model_manager=lambda current, *, startup: events.append((current, startup)) or ready,
        ),
    }
    original_import = builtins.__import__

    def intercept(name, *args, **kwargs):
        if name == "frontend.ui":
            pytest.fail("The setup process loaded the application UI")
        if name in modules:
            return modules[name]
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", intercept)
    monkeypatch.setattr(main, "_launch_application", lambda root: events.append("app") or 0)
    assert main.main() == 0
    expected = [(catalog, True), "app"] if ready else [(catalog, True)]
    assert events == expected


def test_main_uses_project_python_when_the_shared_python_has_opencv_conflicts(tmp_path, monkeypatch):
    import main
    from core.setup import setup_libraries
    from frontend.setup import model_manager

    shared = tmp_path / "shared-python"
    shared.mkdir()
    metadata = shared / "opencv_python_headless-4.13.0.92.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: opencv-python-headless\nVersion: 4.13.0.92\n", encoding="utf-8")
    project = tmp_path / "project"
    environment = project / ".venv"
    python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    (environment / "pyvenv.cfg").touch()
    monkeypatch.setattr(main, "__file__", str(project / "main.py"))
    monkeypatch.setattr(setup_libraries.sysconfig, "get_path", lambda name: str(shared))
    monkeypatch.setattr(model_manager, "run_model_manager", lambda *_args, **_kwargs: pytest.fail("Setup ran in shared Python"))
    calls = []
    monkeypatch.setattr(main.subprocess, "call", lambda command, cwd: calls.append((command, cwd)) or 17)

    assert main.main() == 17
    assert calls == [([str(python), str(project / "main.py")], project)]
    assert (metadata / "METADATA").is_file()


def test_launcher_runs_with_a_fresh_python_and_project_working_directory(tmp_path):
    import main

    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "__init__.py").touch()
    (frontend / "ui.py").write_text(
        "class ControlPanel:\n"
        "    def mainloop(self):\n"
        "        from pathlib import Path\n"
        "        Path('launched.txt').write_text('running', encoding='utf-8')\n",
        encoding="utf-8",
    )
    assert main._launch_application(tmp_path) == 0
    assert (tmp_path / "launched.txt").read_text(encoding="utf-8") == "running"



def test_dashboard_is_visible_when_its_first_mainloop_starts():
    script = dedent("""
        import keyboard
        import win32con
        import win32gui

        from frontend.ui import ControlPanel

        keyboard.add_hotkey = lambda *args: None
        panel = ControlPanel()
        state = []

        def inspect_startup():
            try:
                hwnd = win32gui.GetAncestor(panel.winfo_id(), win32con.GA_ROOT)
                state.extend((panel.state(), bool(win32gui.IsWindowVisible(hwnd))))
            finally:
                panel.quit_all()

        panel.after(250, inspect_startup)
        panel.mainloop()
        assert state == ["normal", True], state
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, capture_output=True,
        text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr


def test_launch_application_preserves_python_isolation_flags(tmp_path, monkeypatch):
    import main

    monkeypatch.setattr(main.sys, "flags", SimpleNamespace(ignore_environment=1, no_user_site=1))
    commands = []
    monkeypatch.setattr(main.subprocess, "call", lambda command, cwd, **kwargs: commands.append((command, cwd)) or 0)

    assert main._launch_application(tmp_path) == 0
    assert len(commands) == 1
    command, cwd = commands[0]
    assert cwd == tmp_path
    assert command[0] == sys.executable
    c_index = command.index("-c")
    assert "-E" in command[:c_index]
    assert "-s" in command[:c_index]


def test_opencv_relaunch_preserves_python_isolation_flags(tmp_path, monkeypatch):
    import main
    from core.setup import setup_libraries
    from frontend.setup import model_manager

    shared = tmp_path / "shared-python"
    shared.mkdir()
    metadata = shared / "opencv_python_headless-4.13.0.92.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: opencv-python-headless\nVersion: 4.13.0.92\n", encoding="utf-8")
    project = tmp_path / "project"
    environment = project / ".venv"
    python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    (environment / "pyvenv.cfg").touch()

    monkeypatch.setattr(main, "__file__", str(project / "main.py"))
    monkeypatch.setattr(main.sys, "flags", SimpleNamespace(ignore_environment=1, no_user_site=1))
    monkeypatch.setattr(setup_libraries.sysconfig, "get_path", lambda name: str(shared))
    monkeypatch.setattr(model_manager, "run_model_manager", lambda *_args, **_kwargs: pytest.fail("Setup ran in shared Python"))
    calls = []
    monkeypatch.setattr(main.subprocess, "call", lambda command, cwd, **kwargs: calls.append((command, cwd)) or 17)

    assert main.main() == 17
    assert calls == [([str(python), "-E", "-s", str(project / "main.py")], project)]


def test_main_uses_project_python_when_system_site_packages_is_read_only(tmp_path, monkeypatch):
    import main
    from core.setup import setup_libraries
    from frontend.setup import model_manager

    shared = tmp_path / "program-files-python"
    shared.mkdir()
    project = tmp_path / "project"
    environment = project / ".venv"
    python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    (environment / "pyvenv.cfg").touch()

    monkeypatch.setattr(main, "__file__", str(project / "main.py"))
    monkeypatch.setattr(setup_libraries.sysconfig, "get_path", lambda name: str(shared))
    monkeypatch.setattr(setup_libraries, "site_packages_writable", lambda: False)
    monkeypatch.setattr(model_manager, "run_model_manager", lambda *_args, **_kwargs: pytest.fail("Setup ran in read-only Python"))
    calls = []
    monkeypatch.setattr(main.subprocess, "call", lambda command, cwd, **kwargs: calls.append((command, cwd)) or 23)

    assert main.main() == 23
    assert calls == [([str(python), str(project / "main.py")], project)]

