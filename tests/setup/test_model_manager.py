import gc
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.setup.setup_types import InstallationItem


@dataclass
class _Resource:
    item: InstallationItem
    path: Path
    label: str
    section: str = "models"
    group: str = "Flash"
    description: str = "Dịch Nhật → Việt"
    expected_version: str | None = None
    download_size: int | None = 200
    installable: bool = True
    removable: bool = False

    def installed_version(self):
        return None

    def partial_size(self):
        return 0

    def remove(self):
        self.path.unlink()


class _Catalog:
    def __init__(self, folder, *, first_run=True):
        self.first_run = first_run
        self.scan_threads = []
        self.resources = tuple(
            self._resource(folder, key, section, optional)
            for key, section, optional in (
                ("flash", "models", False), ("pywebview", "libraries", True),
                ("qwen", "models", True),
            )
        )
        self.required = (self.resources[0].item,)
        self.quick_items = tuple(resource.item for resource in self.resources[:2])

    def _resource(self, folder, key, section, optional):
        path = folder / key

        def is_ready():
            self.scan_threads.append(threading.get_ident())
            return path.is_file()

        item = InstallationItem(key, key, "library" if section == "libraries" else "model",
                                is_ready, lambda progress: path.touch(), optional=optional)
        return _Resource(item, path, key, section)

    def mark_initialized(self):
        self.first_run = False


@pytest.fixture(scope="module")
def tk_root():
    gc.collect()
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    window.withdraw()
    try:
        yield window
    finally:
        window.destroy()
        gc.collect()


@pytest.fixture
def root(tk_root):
    yield tk_root
    for child in tk_root.winfo_children():
        child.destroy()


def _widget_with_text(widget, label):
    if "text" in widget.keys() and widget.cget("text") == label:
        return widget
    for child in widget.winfo_children():
        match = _widget_with_text(child, label)
        if match is not None:
            return match
    return None


@pytest.mark.parametrize("startup,lang,label", [(True, "VI", "Hướng dẫn"), (False, "EN", "Guide")])
def test_manager_guide_available_before_and_after_setup(root, tmp_path, monkeypatch, startup, lang, label):
    from frontend.setup import model_manager

    window = tk.Toplevel(root)
    messages = []
    monkeypatch.setattr(model_manager.messagebox, "showinfo", lambda title, text, **kwargs: messages.append((title, text, kwargs)))
    manager = model_manager._ModelManager(window, _Catalog(tmp_path), startup=startup, lang=lang,
                                          allow_remove=True, prepare_change=None, finish=lambda: None)
    try:
        _widget_with_text(window, label).invoke()
        assert len(messages) == 1
        assert messages[0][2]["parent"] is window
        assert ("Flash" in messages[0][1] and ("Mô hình" if lang == "VI" else "Models") in messages[0][1])
    finally:
        manager.stop()
        window.destroy()


def test_missing_hook_runtime_opens_the_official_download(root, monkeypatch):
    from frontend.setup import model_manager

    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    actions = tk.Frame(root)
    window = SimpleNamespace(
        _text=lambda vi, en: vi, detail_actions=actions, job=None, changing=False,
        _check=lambda: None, allow_remove=False,
    )
    resource = SimpleNamespace(
        item=SimpleNamespace(key="system:vc-redist-x64"), installable=False,
        source="https://aka.ms/vc14/vc_redist.x64.exe",
    )

    model_manager._ModelManager._render_actions(window, resource, model_manager._ResourceStatus())
    _widget_with_text(actions, "Mở trang tải").invoke()

    assert opened == [resource.source]


def test_ready_startup_initializes_without_tk(tmp_path, monkeypatch):
    from frontend.setup import model_manager

    catalog = _Catalog(tmp_path)
    catalog.resources[0].path.touch()

    def unexpected_tk():
        pytest.fail("A ready startup should not create a Tk window")

    monkeypatch.setattr(model_manager.tk, "Tk", unexpected_tk)
    assert model_manager.run_model_manager(catalog, startup=True)
    assert catalog.first_run is False


def test_quick_install_includes_optional_libraries_and_restores_grab(root, tmp_path, monkeypatch):
    from frontend.setup import model_manager

    parent = tk.Toplevel(root)
    parent.grab_set()
    catalog = _Catalog(tmp_path)
    observed = []

    def install(items, *, parent, install_now, batch_progress, allow_pause):
        observed.append(([(item.key, item.optional) for item in items], install_now, batch_progress, allow_pause))
        for item in items:
            item.install(lambda completed, total: None)
        return True

    def interact():
        dialog = root.grab_current()
        quick = _widget_with_text(dialog, "Cài nhanh Flash")
        finished = _widget_with_text(dialog, "Flash đã sẵn sàng")
        if quick is not None and not quick.instate(["disabled"]):
            quick.invoke()
        elif finished is not None and finished.winfo_viewable():
            _widget_with_text(dialog, "Đóng").invoke()
            return
        root.after(30, interact)

    def abort():
        window = root.grab_current()
        if window is not None and window != parent:
            window.destroy()

    monkeypatch.setattr(model_manager, "run_setup", install)
    watchdog = root.after(3000, abort)
    root.after(50, interact)
    try:
        model_manager.run_model_manager(catalog, parent=parent)
        assert observed == [([("flash", False), ("pywebview", False)], True, True, True)]
        assert not catalog.first_run
        assert not catalog.resources[2].path.exists()
        assert all(thread_id != threading.get_ident() for thread_id in catalog.scan_threads)
        assert root.grab_current() == parent
    finally:
        root.after_cancel(watchdog)


def test_startup_keeps_continue_disabled_after_quick_if_saved_pipeline_is_missing(root, tmp_path, monkeypatch):
    from frontend.setup import model_manager

    parent = tk.Toplevel(root)
    catalog = _Catalog(tmp_path)
    catalog.required = (catalog.resources[2].item,)
    seen = []

    def install(items, **options):
        for item in items:
            item.install(lambda completed, total: None)
        return True

    def interact():
        dialog = root.grab_current()
        quick = _widget_with_text(dialog, "Cài nhanh Flash")
        if quick is not None and quick.winfo_viewable():
            quick.invoke()
        elif _widget_with_text(dialog, "Tải") is not None:
            detail = _widget_with_text(dialog, "qwen")
            proceed = _widget_with_text(dialog, "Tiếp tục")
            seen.append((detail is not None, proceed.instate(["disabled"])))
            _widget_with_text(dialog, "Tải").invoke()
        elif _widget_with_text(dialog, "Tiếp tục").instate(["!disabled"]):
            _widget_with_text(dialog, "Tiếp tục").invoke()
            return
        root.after(35, interact)

    def abort():
        window = root.grab_current()
        if window is not None:
            window.destroy()

    monkeypatch.setattr(model_manager, "run_setup", install)
    watchdog = root.after(3000, abort)
    root.after(75, interact)
    try:
        assert model_manager.run_model_manager(catalog, parent=parent, startup=True)
        assert seen == [(True, True)]
        assert not catalog.first_run
    finally:
        root.after_cancel(watchdog)


@pytest.mark.parametrize("selected_for_translation", [False, True])
def test_removal_requires_confirmation_and_idle_worker(root, tmp_path, monkeypatch, selected_for_translation):
    from frontend.setup import model_manager

    parent = tk.Toplevel(root)
    catalog = _Catalog(tmp_path, first_run=False)
    qwen = catalog.resources[2]
    qwen.path.touch()
    qwen.removable = True
    if selected_for_translation:
        catalog.required += (qwen.item,)
    decisions = iter([False, True, True])
    gates = iter([False, True])
    checkpoints = []

    def interact():
        dialog = root.grab_current()
        remove = _widget_with_text(dialog, "Gỡ")
        if remove is not None and remove.instate(["!disabled"]) and len(checkpoints) < 3:
            remove.invoke()
            checkpoints.append(qwen.path.exists())
        elif len(checkpoints) == 3 and _widget_with_text(dialog, "Tải") is not None:
            _widget_with_text(dialog, "Đóng").invoke()
            return
        else:
            tree = next((widget for widget in _descendants(dialog)
                         if widget.winfo_class() == "Treeview" and widget.exists("qwen")), None)
            if tree is not None and tree.selection() != ("qwen",):
                tree.selection_set("qwen")
        root.after(35, interact)

    def abort():
        window = root.grab_current()
        if window is not None:
            window.destroy()

    def confirm(_title, prompt, **_options):
        assert ("Cấu hình hiện tại" in prompt) == selected_for_translation
        return next(decisions)

    monkeypatch.setattr(model_manager.messagebox, "askokcancel", confirm)
    watchdog = root.after(3000, abort)
    root.after(50, interact)
    try:
        model_manager.run_model_manager(catalog, parent=parent, prepare_change=lambda: next(gates))
        assert checkpoints[:2] == [True, True]
        assert len(checkpoints) == 3
        assert not qwen.path.exists()
    finally:
        root.after_cancel(watchdog)


def _descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from _descendants(child)


def test_refresh_selected_resource_only(root, tmp_path):
    from frontend.setup import model_manager

    catalog = _Catalog(tmp_path, first_run=False)
    window = tk.Toplevel(root)
    manager = model_manager._ModelManager(window, catalog, startup=False, lang="VI",
                                          allow_remove=True, prepare_change=None, finish=lambda: None)
    try:
        window.after(90, window.quit)
        window.mainloop()
        assert manager.job is None
        catalog.scan_threads.clear()
        catalog.resources[0].path.touch()
        manager.selection[manager.section] = "flash"
        manager._check()
        window.after(90, window.quit)
        window.mainloop()
        assert manager.job is None
        assert len(catalog.scan_threads) == 1
        assert manager.statuses["flash"].ready
        assert "pywebview" in manager.statuses
    finally:
        manager.stop()
        window.destroy()


def test_refresh_shares_snapshots_across_all_resources(root, tmp_path, monkeypatch):
    from core.setup import setup_libraries
    from frontend.setup import model_manager

    pkg_dir = tmp_path / "pkgs"
    pkg_dir.mkdir()
    for pkg in ("pkg-one", "pkg-two"):
        dist = pkg_dir / f"{pkg.replace('-', '_')}-1.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Name: {pkg}\nVersion: 1.0\n", encoding="utf-8")

    discover_calls = []
    original_discover = setup_libraries.metadata.Distribution.discover

    def counting_discover(*args, **kwargs):
        discover_calls.append((args, kwargs))
        return original_discover(*args, **kwargs)

    snapshot_entries = 0
    original_model_snapshot = model_manager.model_readiness_snapshot

    def counting_model_snapshot():
        nonlocal snapshot_entries
        snapshot_entries += 1
        return original_model_snapshot()

    monkeypatch.setattr(setup_libraries.metadata.Distribution, "discover", counting_discover)
    monkeypatch.setattr(model_manager, "model_readiness_snapshot", counting_model_snapshot)

    search_path = [str(pkg_dir)]
    catalog = _Catalog(tmp_path, first_run=False)
    for resource, pkg in zip(catalog.resources[:2], ("pkg-one", "pkg-two")):
        resource.item = InstallationItem(
            resource.item.key, resource.item.label, resource.item.category,
            lambda pkg=pkg: setup_libraries._distribution(pkg, search_path) is not None,
            resource.item.install,
            optional=resource.item.optional,
        )
    catalog.required = (catalog.resources[0].item,)

    window = tk.Toplevel(root)
    manager = model_manager._ModelManager(window, catalog, startup=False, lang="VI",
                                          allow_remove=True, prepare_change=None, finish=lambda: None)
    try:
        window.after(90, window.quit)
        window.mainloop()
        assert manager.job is None
        assert len(discover_calls) == 1
        assert snapshot_entries == 1
    finally:
        manager.stop()
        window.destroy()


def test_model_readiness_snapshot_is_reentrant_and_preserves_outer_cache(tmp_path, monkeypatch):
    from core.setup import setup_models

    probes = []
    original_find = setup_models._find_ready_path

    def counting_find(caches, model):
        probes.append(model.key)
        return original_find(caches, model)

    monkeypatch.setattr(setup_models, "_find_ready_path", counting_find)

    with setup_models.model_readiness_snapshot():
        setup_models.resolve_model(tmp_path, "translate-ja-en")
        assert len(probes) == 1

        with setup_models.model_readiness_snapshot():
            setup_models.resolve_model(tmp_path, "translate-ja-en")
            assert len(probes) == 1

        # Exiting the inner snapshot must not clear the outer cache.
        setup_models.resolve_model(tmp_path, "translate-ja-en")
        assert len(probes) == 1


@pytest.mark.parametrize("catalog_lang", ["VI", "EN"])
def test_english_model_manager_renders_english_groups_labels_and_descriptions(root, tmp_path, monkeypatch, catalog_lang):
    import re
    from core.setup.setup_catalog import build_setup_catalog
    from frontend.setup import model_manager

    for name in ("requirements.txt", "requirements-nodeps.txt", "requirements-live.txt"):
        (tmp_path / name).touch()
    (tmp_path / "requirements.txt").write_text("pywebview==6.2.1\n", encoding="utf-8")
    (tmp_path / "requirements-live.txt").write_text("numpy==2.2.6\nctranslate2==4.8.5\n", encoding="utf-8")

    catalog = build_setup_catalog(tmp_path) if catalog_lang == "VI" else build_setup_catalog(tmp_path, lang="EN")
    window = tk.Toplevel(root)
    manager = model_manager._ModelManager(window, catalog, startup=False, lang="EN",
                                          allow_remove=True, prepare_change=None, finish=lambda: None)
    vietnamese_diacritics = re.compile(r"[\u00c0-\u024f\u1e00-\u1eff]")
    try:
        deadline = 40
        while manager.job is not None and deadline > 0:
            window.after(30, window.quit)
            window.mainloop()
            deadline -= 1
        assert manager.job is None

        manager.section = "runtimes"
        manager.selection["runtimes"] = "live-qwen-eagle3-v2-4b"
        manager._render_tree()

        group_texts = [manager.tree.item(group_id, "text") for group_id in manager.tree.get_children()]
        assert group_texts == ["Qwen Runtimes", "Qwen Acceleration", "Singularity Acceleration", "Live Trans Environment"]
        assert manager.tree.item("system:live-python", "text") == "Live Trans Python"

        detail_texts = [
            child.cget("text") for child in _descendants(manager.detail_content)
            if "text" in child.keys() and child.cget("text")
        ]
        assert any("Optional · Next-generation Live EAGLE 3 v2" in text for text in detail_texts)
        manager.selection["runtimes"] = "live-qwen-eagle3-v3-4b"
        manager._render_tree()
        detail_texts = [
            child.cget("text") for child in _descendants(manager.detail_content)
            if "text" in child.keys() and child.cget("text")
        ]
        assert any("Optional · Compact Live EAGLE 3 v3" in text for text in detail_texts)
        manager.selection["runtimes"] = "live-qwen-eagle3-v5-4b-live-v1-q4_k_m"
        manager._render_tree()
        detail_texts = [
            child.cget("text") for child in _descendants(manager.detail_content)
            if "text" in child.keys() and child.cget("text")
        ]
        assert any("Optional · Quant-aware Live EAGLE 3 v5 (Q4_K_M)" in text for text in detail_texts)
        for text in (*group_texts, *detail_texts):
            assert not vietnamese_diacritics.search(text), f"Untranslated text in English Model Manager: {text!r}"

        for section in ("models", "libraries"):
            manager.section = section
            manager._render_tree()
            for group_id in manager.tree.get_children():
                group_label = manager.tree.item(group_id, "text")
                assert not vietnamese_diacritics.search(group_label), f"Untranslated group in {section}: {group_label!r}"
                for item_id in manager.tree.get_children(group_id):
                    item_label = manager.tree.item(item_id, "text")
                    assert not vietnamese_diacritics.search(item_label), f"Untranslated item in {section}: {item_label!r}"
    finally:
        manager.stop()
        window.destroy()


def test_model_manager_tab_bar_shares_backdrop_and_switches_sections(root, tmp_path):
    from time import monotonic, sleep
    from frontend.setup import model_manager

    catalog = _Catalog(tmp_path, first_run=False)
    window = tk.Toplevel(root)
    manager = model_manager._ModelManager(window, catalog, startup=False, lang="VI",
                                          allow_remove=True, prepare_change=None, finish=lambda: None)
    try:
        deadline = monotonic() + 3
        while monotonic() < deadline:
            window.update()
            target = manager._theme.layers[manager.tab_bar][0]
            if hasattr(target, "wallpaper") and manager.job is None:
                break
            sleep(0.01)

        assert all(widget.winfo_class() != "TNotebook" for widget in _descendants(window))
        assert manager.tab_bar in manager._theme.layers
        target, strength, _ = manager._theme.layers[manager.tab_bar]
        assert strength == 0.43
        assert hasattr(target, "wallpaper")
        assert manager.tab_bar.winfo_children()[0] is target

        assert manager.section == "models"
        assert manager._tab_buttons["models"].cget("style") == "Manager.TabActive.TButton"
        assert manager._tab_buttons["libraries"].cget("style") == "Manager.Tab.TButton"

        manager._tab_buttons["libraries"].invoke()
        window.update()
        assert manager.section == "libraries"
        assert manager._tab_buttons["libraries"].cget("style") == "Manager.TabActive.TButton"
        assert manager._tab_buttons["models"].cget("style") == "Manager.Tab.TButton"
        assert manager.tree.exists("pywebview")
    finally:
        manager.stop()
        window.destroy()
