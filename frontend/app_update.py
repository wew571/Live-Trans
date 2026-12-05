"""UI state for the Windows application updater."""

import logging
from http.client import HTTPException
from threading import Thread

import customtkinter as ctk

from core import app_update

_LOG = logging.getLogger(__name__)
LABELS = {
    "VI": {
        "automatic": "Tự động kiểm tra và tải", "check": "Kiểm tra ngay",
        "install": "Thoát và cập nhật", "available": "Có bản cập nhật v{version}",
        "idle": "Phiên bản hiện tại v{version}", "checking": "Đang kiểm tra và tải từ GitHub…",
        "current": "Bạn đang dùng bản mới nhất", "ready": "Đã tải bản v{version}",
        "error": "Chưa tải được bản cập nhật. Hãy thử lại.",
        "save_error": "Chưa lưu được tùy chọn cập nhật.",
        "install_error": "Chưa mở được bộ cài. Hãy thử lại.",
    },
    "EN": {
        "automatic": "Check and download automatically", "check": "Check now",
        "install": "Exit and update", "available": "Update v{version} available",
        "idle": "Installed version v{version}", "checking": "Checking and downloading from GitHub…",
        "current": "You’re up to date", "ready": "Version v{version} downloaded",
        "error": "Could not download the update. Try again.",
        "save_error": "Could not save the update preference.",
        "install_error": "Could not launch Setup. Try again.",
    },
}


class AppUpdates:
    def __init__(self, root, post_ui, on_change, install):
        self.root = root
        self.version = app_update.installed_version(root)
        self.update = app_update.cached_update(root, self.version) if self.version else None
        self.state = "ready" if self.update else "idle"
        self._post_ui = post_ui
        self._on_change = on_change
        self._install = install

    def action(self, action, language):
        if not self.version:
            return None
        if action in ("on", "off"):
            try:
                app_update.set_automatic_enabled(self.root, action == "on")
            except OSError:
                _LOG.exception("Could not save the automatic update preference")
                if self.state != "checking":
                    self.state = "save_error"
            else:
                if action == "on":
                    self.check_automatically()
        elif action == "check":
            self._check()
        elif action == "install" and self.update and self.state != "checking":
            try:
                self._install(self.update)
            except (OSError, app_update.UpdateError):
                _LOG.exception("Could not launch the Windows update")
                self.state = "install_error"
        labels = LABELS[language]
        return {
            "enabled": app_update.automatic_enabled(self.root),
            "busy": self.state == "checking",
            "ready": self.update is not None,
            "status": labels[self.state].format(version=self.update.version if self.update else self.version),
            "labels": {key: labels[key] for key in ("automatic", "check", "install")},
        }

    def check_automatically(self):
        if self.version and app_update.automatic_check_due(self.root):
            self._check()

    def _check(self):
        if self.state == "checking":
            return
        self.state = "checking"
        try:
            app_update.record_check(self.root)
        except OSError:
            _LOG.exception("Could not store the application update timestamp")
        Thread(target=self._download, daemon=True, name="app-update").start()
        self._on_change()

    def _download(self):
        try:
            update = app_update.fetch_update(self.root, self.version)
        except (OSError, ValueError, HTTPException, app_update.UpdateError):
            _LOG.exception("Application update check failed")
            self._post_ui(lambda: self._finish("error", self.update))
        else:
            self._post_ui(lambda: self._finish("ready" if update else "current", update))

    def _finish(self, state, update):
        self.state, self.update = state, update
        self._on_change()


class UpdateSettings(ctk.CTkFrame):
    def __init__(self, master, on_update, initial):
        super().__init__(master, fg_color="transparent")
        self._on_update = on_update
        labels = initial["labels"]
        self._automatic = ctk.CTkSwitch(self, text=labels["automatic"], command=self._toggle)
        self._automatic.pack(side="top", anchor="w")
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x")
        self._check = ctk.CTkButton(row, text=labels["check"], width=110, command=lambda: self._refresh("check"))
        self._check.pack(side="left", padx=(0, 8))
        self._install = ctk.CTkButton(
            row, text=labels["install"], width=135, command=lambda: self._refresh("install"),
        )
        self._status = ctk.CTkLabel(self, text="", text_color="#bac2de", wraplength=370, justify="left")
        self._status.pack(anchor="w")
        self._job = None
        self._render(initial)

    def _toggle(self):
        self._refresh("on" if self._automatic.get() else "off")

    def _refresh(self, action="status"):
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        self._render(self._on_update(action))

    def _render(self, data):
        if data["enabled"]:
            self._automatic.select()
        else:
            self._automatic.deselect()
        self._status.configure(text=data["status"])
        self._check.configure(state="disabled" if data["busy"] else "normal")
        self._install.configure(state="disabled" if data["busy"] else "normal")
        if data["ready"] and not self._install.winfo_manager():
            self._install.pack(side="left")
        elif not data["ready"]:
            self._install.pack_forget()
        if data["busy"]:
            self._job = self.after(500, self._refresh)

    def apply_appearance(self, theme, *, text_color, muted_color, is_standard=False):
        switch_color = theme.control if is_standard else theme.selected
        self._automatic.configure(progress_color=switch_color, text_color=text_color)
        for button in (self._check, self._install):
            button.configure(fg_color=theme.control, hover_color=theme.hover, text_color=text_color)
        self._status.configure(text_color=muted_color)

    def destroy(self):
        if self._job is not None:
            self.after_cancel(self._job)
        super().destroy()
