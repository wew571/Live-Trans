"""Native setup and resource manager, available before app dependencies load."""

import inspect
import logging
import tkinter as tk
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from tkinter import messagebox, ttk

from core.config import APP_ICON_PATH, APP_NAME
from core.setup.setup_catalog import VC_REDIST_X64_KEY
from core.setup.setup_libraries import distributions_snapshot
from core.setup.setup_models import model_readiness_snapshot
from frontend.setup.setup_window import _configure_styles, _scan, run_setup
from frontend.windows_shell import set_process_app_id


_LOG = logging.getLogger(__name__)
_SECTIONS = {
    "models": ("Mô hình", "Models"),
    "runtimes": ("Bộ chạy", "Runtimes"),
    "libraries": ("Thư viện", "Libraries"),
}


@dataclass(frozen=True)
class _ResourceStatus:
    ready: bool = False
    partial: int | None = None
    version: str | None = None
    path: Path | None = None
    removable: bool = False
    error: Exception | None = None


def _read_status(resource):
    with model_readiness_snapshot(), distributions_snapshot():
        return _probe_status(resource)


def _probe_status(resource):
    try:
        ready = resource.item.is_ready()
        error = None
    except Exception as exc:
        ready, error = False, exc
    try:
        return _ResourceStatus(
            ready=ready,
            partial=0 if ready else resource.partial_size(),
            version=resource.installed_version(),
            path=resource.path,
            removable=resource.removable,
            error=error,
        )
    except Exception as exc:
        _LOG.debug("Could not read resource details for %s", resource.item.key, exc_info=exc)
        return _ResourceStatus(ready=ready, error=error)


def _format_size(size):
    if size is None:
        return "—"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.2f}".rstrip("0").rstrip(".") + f" {unit}"
        size /= 1000


class _ModelManager:
    def __init__(self, window, catalog, *, startup, lang, allow_remove, prepare_change, finish):
        self.window = window
        self.catalog = catalog
        self.startup = startup
        self.english = lang.upper().startswith("EN")
        self.allow_remove = allow_remove
        self.prepare_change = prepare_change
        self.finish = finish
        self.resources = {resource.item.key: resource for resource in catalog.resources}
        self.required_keys = {item.key for item in catalog.required}
        self.quick_keys = {item.key for item in catalog.quick_items}
        self.statuses = {}
        self.missing_required = self.required_keys.copy()
        self.section = "models"
        self.selection = {}
        self.expanded = {}
        self.first_run = False
        self.quick_complete = False
        self.show_next = False
        self.accepted = False
        self.changing = False
        self.job = None
        self.poll_timer = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-manager")

        self._build()
        self._refresh()

    def _text(self, vi, en):
        return en if self.english else vi

    def _group_text(self, resource):
        text = getattr(resource, "group_en" if self.english else "group_vi", "")
        return text or resource.group

    def _label_text(self, resource):
        text = getattr(resource, "label_en" if self.english else "label_vi", "")
        return text or resource.label

    def _description_text(self, resource):
        text = getattr(resource, "description_en" if self.english else "description_vi", "")
        return text or resource.description

    def _build(self):
        tr = self._text
        window = self.window
        title = tr(f"Thiết lập {APP_NAME}", f"{APP_NAME} Setup") if self.startup else tr(
            "Quản lý mô hình", "Model Manager"
        )
        window.title(title)
        window.minsize(720, 560)
        window.geometry("870x605")
        window.protocol("WM_DELETE_WINDOW", self._close)
        window.bind("<Escape>", lambda event: self._close())
        _configure_styles(window)
        if APP_ICON_PATH.is_file():
            try:
                window.iconbitmap(str(APP_ICON_PATH))
            except tk.TclError:
                pass

        style = ttk.Style(window)
        panel = "#241a32"
        style.configure("Panel.TFrame", background=panel)
        for label_style in ("Panel.TLabel", "Group.TLabel", "AddonStatus.TLabel", "AddonReady.TLabel"):
            style.configure(label_style, background=panel)
        style.configure("Manager.Status.TLabel", background="#37223c", foreground="#ffdaeb", padding=(6, 2))
        foreground = style.lookup("TLabel", "foreground")
        border = "#45475a"
        tab_hover = "#342548"
        tab_active = "#783958"
        tab_active_hover = "#8a4467"
        style.configure("Manager.Tab.TButton", background=panel, foreground=foreground, padding=(15, 6),
                        bordercolor=border, lightcolor=panel, darkcolor=panel, focuscolor=panel,
                        font=("Segoe UI", 9))
        style.map("Manager.Tab.TButton", background=[("active", tab_hover)],
                  lightcolor=[("active", tab_hover)], darkcolor=[("active", tab_hover)],
                  focuscolor=[("active", tab_hover)])
        style.configure("Manager.TabActive.TButton", background=tab_active, foreground="#fff4fa", padding=(15, 6),
                        bordercolor="#a26383", lightcolor=tab_active, darkcolor=tab_active, focuscolor=tab_active,
                        font=("Segoe UI", 9, "bold"))
        style.map("Manager.TabActive.TButton", background=[("active", tab_active_hover)],
                  lightcolor=[("active", tab_active_hover)], darkcolor=[("active", tab_active_hover)],
                  focuscolor=[("active", tab_active_hover)])
        style.configure("Manager.Treeview", background=panel, fieldbackground=panel, foreground=foreground,
                        rowheight=28, borderwidth=0, bordercolor=border, lightcolor=panel, darkcolor=panel,
                        font=("Segoe UI", 9))
        style.map("Manager.Treeview", background=[("selected", "#804261")],
                  foreground=[("selected", "#e0ecff")])
        style.configure("Manager.Treeview.Heading", background="#313244", foreground=foreground,
                        bordercolor=border, lightcolor="#313244", darkcolor="#313244",
                        font=("Segoe UI", 9, "bold"))
        style.map("Manager.Treeview.Heading", background=[("active", "#313244")])
        style.configure("Manager.TEntry", fieldbackground=panel, foreground=foreground, padding=(4, 3),
                        bordercolor=border, lightcolor=panel, darkcolor=panel)
        style.map("Manager.TEntry", fieldbackground=[("readonly", panel)])

        content = ttk.Frame(window)
        content.pack(fill="both", expand=True, padx=18, pady=14)
        heading = tk.Canvas(content, height=44, highlightthickness=0, bg="#39233e")
        heading.create_text(6, 22, text=title, anchor="w", font=("Segoe UI", -25, "bold"), fill="#fff5fb")
        heading.pack(fill="x", pady=(0, 8))
        self.banner = ttk.Frame(content, padding=(12, 9), style="Panel.TFrame")
        self.banner_text = ttk.Frame(self.banner, style="Panel.TFrame")
        self.banner_text.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self.banner_title = ttk.Label(self.banner_text, style="Group.TLabel")
        self.banner_title.pack(anchor="w")
        self.banner_note = ttk.Label(self.banner_text, style="Panel.TLabel", justify="left")
        self.banner_note.pack(anchor="w", fill="x")
        self.banner_extra = ttk.Label(self.banner_text, style="AddonStatus.TLabel", justify="left")
        self.banner_extra.pack(anchor="w", fill="x", pady=(2, 0))
        self.banner_text.bind("<Configure>", self._resize_banner)
        self.quick_button = ttk.Button(self.banner, style="Install.TButton", command=self._install_quick)

        self.tab_bar = ttk.Frame(content)
        self.tab_bar.pack(fill="x", pady=(2, 0))
        self._tab_buttons = {}
        for index, (section, labels) in enumerate(_SECTIONS.items()):
            button = ttk.Button(
                self.tab_bar, text=tr(*labels), width=0,
                command=lambda key=section: self._select_section(key),
            )
            button.pack(side="left", padx=(0 if index == 0 else 4, 0))
            self._tab_buttons[section] = button
        self._sync_tabs()

        body = ttk.Frame(content)
        body.columnconfigure(0, weight=1, minsize=390)
        body.columnconfigure(1, minsize=263)
        body.rowconfigure(0, weight=1)
        catalog_panel = ttk.Frame(body)
        catalog_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        catalog_panel.columnconfigure(0, weight=1)
        catalog_panel.rowconfigure(1, weight=1)
        self.summary = ttk.Label(catalog_panel, style="Manager.Status.TLabel")
        self.summary.grid(row=0, column=0, sticky="w", pady=(0, 5))
        self.tree = ttk.Treeview(catalog_panel, columns=("status", "size"), selectmode="browse",
                                 style="Manager.Treeview")
        self.tree.heading("#0", text=tr("Tài nguyên", "Resource"), anchor="w")
        self.tree.heading("status", text=tr("Trạng thái", "Status"), anchor="w")
        self.tree.heading("size", text=tr("Tải xuống", "Download"), anchor="e")
        self.tree.column("#0", width=218, minwidth=175)
        self.tree.column("status", width=100, minwidth=86, stretch=False)
        self.tree.column("size", width=70, minwidth=62, stretch=False, anchor="e")
        self.tree.tag_configure("ready", foreground="#a6e3a1")
        self.tree.tag_configure("missing", foreground="#f9e2af")
        self.tree.tag_configure("group", background="#38253f", foreground="#ffdaea", font=("Segoe UI", 9, "bold"))
        self.tree.grid(row=1, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(catalog_panel, orient="vertical", command=self.tree.yview)
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<<TreeviewSelect>>", self._select_resource)

        self.details = ttk.Frame(body, width=263, padding=(10, 9), style="Panel.TFrame")
        self.details.grid(row=0, column=1, sticky="nsew")
        self.details.grid_propagate(False)
        self.details.columnconfigure(0, weight=1)
        self.details.rowconfigure(0, weight=1)
        self.detail_canvas = tk.Canvas(self.details, background=panel, highlightthickness=0, yscrollincrement=18)
        self.detail_canvas.grid(row=0, column=0, sticky="nsew")
        detail_bar = ttk.Scrollbar(self.details, orient="vertical", command=self.detail_canvas.yview)
        detail_bar.grid(row=0, column=1, sticky="ns")
        self.details.columnconfigure(1, minsize=detail_bar.winfo_reqwidth())

        def position_detail_bar(first, last):
            detail_bar.set(first, last)
            if float(first) <= 0 and float(last) >= 1:
                detail_bar.grid_remove()
            else:
                detail_bar.grid()

        self.detail_canvas.configure(yscrollcommand=position_detail_bar)
        self.detail_content = ttk.Frame(self.detail_canvas, style="Panel.TFrame")
        detail_window = self.detail_canvas.create_window(0, 0, anchor="nw", window=self.detail_content)
        self.detail_content.bind("<Configure>", lambda event: self.detail_canvas.configure(
            scrollregion=(0, 0, event.width, event.height),
        ))
        self.detail_canvas.bind("<Configure>", lambda event: self.detail_canvas.itemconfigure(
            detail_window, width=event.width,
        ))
        self.detail_canvas.bind("<MouseWheel>", self._scroll_detail)
        self.detail_actions = ttk.Frame(self.details, style="Panel.TFrame")
        self.detail_actions.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(9, 0))
        self._render_detail(None)

        footer = ttk.Frame(content)
        footer.pack(side="bottom", fill="x", pady=(10, 0))
        body.pack(fill="both", expand=True, pady=(9, 0))
        self.feedback = ttk.Label(footer, style="Manager.Status.TLabel", justify="left", wraplength=520)
        self.feedback.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.feedback.bind("<Configure>", lambda event: self.feedback.configure(wraplength=event.width))
        self.close_button = ttk.Button(footer, text=tr("Đóng", "Close"), command=self._close)
        self.close_button.pack(side="right")
        ttk.Button(footer, text=tr("Hướng dẫn", "Guide"), command=self._show_guide).pack(side="right", padx=(0, 8))
        self.continue_button = ttk.Button(footer, text=tr("Tiếp tục", "Continue"), command=self._continue,
                                          style="Install.TButton", state="disabled")
        if self.startup:
            self.continue_button.pack(side="right", padx=(0, 8))

        # The first-run installer also runs under Python -S before Pillow and
        # CustomTkinter are installed. Keep that path usable with just Tk.
        try:
            from frontend.seasonal import Backdrop
        except ImportError:
            return
        self._theme = Backdrop(window)
        for layer in (window, content, self.tab_bar, body, catalog_panel, footer):
            self._theme.add(layer, 0.43)
        self._theme.add(heading, 0.58)
        self._theme.add(self.details, 0.76)
        self._theme.add(self.detail_canvas, 0.76)

    def _resize_banner(self, event):
        width = max(1, event.width)
        for label in (self.banner_note, self.banner_extra):
            label.configure(wraplength=width)

    def _show_guide(self):
        tr = self._text
        messagebox.showinfo(
            tr("Hướng dẫn thiết lập và quản lý mô hình", "Setup and model manager guide"),
            tr(
                "Thiết lập lần đầu: bấm Cài nhanh Flash, đợi cài xong rồi bấm Tiếp tục.\n\n"
                "Quản lý tài nguyên: chọn thẻ Mô hình, Bộ chạy hoặc Thư viện, rồi chọn một mục để xem chi tiết và trạng thái. "
                "Bấm Tải hoặc Cài đặt để bổ sung; dùng Kiểm tra để cập nhật trạng thái.\n\n"
                "Để đổi mức dịch, chọn và lưu mức trong Cài đặt. Nếu thiếu tài nguyên, cài các mục được thông báo trong cửa sổ này. "
                "Có thể dùng Gỡ với các mục cho phép và tải lại sau.",
                "First setup: click Quick Flash Setup, wait for installation, then click Continue.\n\n"
                "Manage resources: select Models, Runtimes, or Libraries, then select an item to see its details and status. "
                "Use Download or Install to add it, and Check to refresh its status.\n\n"
                "To change the translation level, choose and save it in Settings. If resources are missing, install the listed items here. "
                "Removable items can be removed and downloaded again later.",
            ),
            parent=self.window,
        )

    def _submit(self, work, done):
        self.job = self.executor.submit(work)
        self.poll_timer = self.window.after(35, self._poll, done)

    def _poll(self, done):
        self.poll_timer = None
        if not self.job.done():
            self.poll_timer = self.window.after(35, self._poll, done)
            return
        job, self.job = self.job, None
        try:
            result = job.result()
        except Exception as exc:
            self.changing = False
            self._render_banner()
            self._render_detail(self.selection.get(self.section))
            self.feedback.configure(text=str(exc))
            _LOG.exception("Model manager operation failed")
        else:
            done(result)

    def _refresh(self, message=None, *, focus_required=False, key=None):
        self.feedback.configure(text=self._text("Đang kiểm tra tài nguyên…", "Checking resources…"))
        resources = self.resources
        required_keys = self.required_keys
        catalog = self.catalog
        previous = self.statuses.copy() if key is not None else {}

        def scan():
            with model_readiness_snapshot(), distributions_snapshot():
                refreshed = resources if key is None else {key: resources[key]}
                statuses = previous | {name: _probe_status(resource) for name, resource in refreshed.items()}
                missing = {name for name, status in statuses.items() if name in required_keys and not status.ready}
                uncataloged = tuple(item for item in catalog.required if item.key not in statuses)
                if uncataloged:
                    missing.update(item.key for item in _scan(uncataloged).missing)
                return statuses, missing, catalog.first_run

        def complete(result):
            previously_ready = self.quick_complete and not self.missing_required
            self.statuses, self.missing_required, self.first_run = result
            self.quick_complete = bool(self.quick_keys) and all(
                self.statuses.get(key, _ResourceStatus()).ready for key in self.quick_keys
            )
            if self.first_run and self.quick_complete and not self.missing_required:
                self.show_next = self.show_next or not previously_ready
                if not self.startup:
                    self._mark_initialized()
            self._save_groups()
            if (self.startup and self.missing_required
                    and (focus_required or (not self.selection and (not self.first_run or self.quick_complete)))):
                self._focus_required()
            self._render_banner()
            self._render_tree()
            if self.startup and self.missing_required and (not self.first_run or self.quick_complete):
                required_hint = self._text(
                    "Cài các mục được đánh dấu Bắt buộc để tiếp tục với cấu hình hiện tại.",
                    "Install the items marked Required to continue with the current configuration.",
                )
                message_with_hint = f"{message} {required_hint}" if message else required_hint
                self.feedback.configure(text=message_with_hint)
            else:
                self.feedback.configure(text=message or "")

        self._submit(scan, complete)
        self._render_banner()
        self._render_detail(self.selection.get(self.section))

    def _render_banner(self):
        tr = self._text
        busy = self.job is not None or self.changing
        self.continue_button.state(["!disabled" if not busy and not self.missing_required else "disabled"])
        self.close_button.state(["disabled" if self.changing else "!disabled"])
        if self.first_run and not self.quick_complete:
            self.banner_title.configure(text=tr("Bắt đầu dịch với Flash", "Start translating with Flash"))
            self.banner_note.configure(text=tr(
                "Bấm Cài nhanh Flash để Live Trans tự cài các thành phần cần cho dịch Nhật → Việt.",
                "Click Quick Flash Setup to install the resources for Japanese → Vietnamese translation.",
            ))
            library_count = sum(item.category == "library" for item in self.catalog.quick_items)
            model_count = len(self.catalog.quick_items) - library_count
            self.banner_extra.configure(text=tr(
                f"{library_count} mục thư viện Python và {model_count} mô hình Flash",
                f"{library_count} Python packages and {model_count} Flash models",
            ))
            self.quick_button.configure(text=tr("Cài nhanh Flash", "Quick Flash Setup"), command=self._install_quick,
                                        style="Install.TButton")
        elif self.show_next and not self.missing_required:
            self.banner_title.configure(text=tr("Flash đã sẵn sàng", "Flash is ready"))
            self.banner_note.configure(text=tr(
                "Ở màn hình chính, bấm Chọn vùng để khoanh vùng chữ rồi bấm Bắt đầu để dịch.",
                "On the main screen, click Select Area to choose the text region, then click Start.",
            ))
            self.banner_extra.configure(text="")
            self.quick_button.configure(text=tr("Đã hiểu", "Got it"), command=self._dismiss_next, style="TButton")
        else:
            self.banner.pack_forget()
            return
        self.quick_button.state(["disabled" if busy else "!disabled"])
        self.quick_button.pack(side="right", anchor="center")
        if not self.banner.winfo_manager():
            self.banner.pack(fill="x", before=self.tab_bar, pady=(0, 10))

    def _dismiss_next(self):
        self.show_next = False
        self._render_banner()

    def _sync_tabs(self):
        for section, button in self._tab_buttons.items():
            button.configure(style="Manager.TabActive.TButton" if section == self.section else "Manager.Tab.TButton")

    def _select_section(self, section):
        if section == self.section:
            return
        self._save_groups()
        self.section = section
        self._sync_tabs()
        self._render_tree()

    def _save_groups(self):
        groups = self.tree.get_children()
        if groups:
            self.expanded[self.section] = {self.tree.item(group, "text") for group in groups
                                           if self.tree.item(group, "open")}

    def _focus_required(self):
        resource = next((row for key, row in self.resources.items() if key in self.missing_required), None)
        if resource is None:
            return
        self.section = resource.section
        self._sync_tabs()
        self.selection[self.section] = resource.item.key
        self.expanded.setdefault(self.section, set()).add(self._group_text(resource))

    def _render_tree(self):
        tr = self._text
        self._sync_tabs()
        rows = [resource for resource in self.resources.values() if resource.section == self.section]
        current = self.selection.get(self.section)
        if current is None and rows:
            best = next((resource for resource in rows if resource.item.key in self.missing_required), rows[0])
            current = best.item.key
            self.selection[self.section] = current
        default_group = {self._group_text(self.resources[current])} if current is not None else set()
        expanded = self.expanded.get(self.section, default_group)
        self.tree.delete(*self.tree.get_children())
        grouped = {}
        for resource in rows:
            grouped.setdefault(self._group_text(resource), []).append(resource)
        total_ready = 0
        for index, (group, resources) in enumerate(grouped.items()):
            group_id = f"group-{index}"
            ready = sum(self.statuses.get(row.item.key, _ResourceStatus()).ready for row in resources)
            total_ready += ready
            self.tree.insert("", "end", iid=group_id, text=group,
                             values=(f"{ready}/{len(resources)}", ""),
                             open=group in expanded, tags=("group",))
            for resource in resources:
                key = resource.item.key
                status = self.statuses.get(key)
                self.tree.insert(group_id, "end", iid=key, text=self._label_text(resource), values=(
                    self._status_label(resource, status), _format_size(resource.download_size),
                ), tags=("ready" if status and status.ready else "missing",))
        self.summary.configure(text=tr(
            f"{len(rows)} mục · {total_ready} sẵn sàng", f"{len(rows)} resources · {total_ready} ready",
        ))
        if current in self.resources and self.tree.exists(current):
            self.tree.selection_set(current)
            if self.tree.item(self.tree.parent(current), "open"):
                self.tree.see(current)
        self._render_detail(current)

    def _select_resource(self, event):
        selected = self.tree.selection()
        if selected and selected[0] in self.resources:
            self.selection[self.section] = selected[0]
            self._render_detail(selected[0])

    def _status_label(self, resource, status):
        tr = self._text
        if status is None:
            return tr("Đang kiểm tra", "Checking")
        if not status.ready and resource.item.key in self.missing_required:
            return tr("Bắt buộc", "Required")
        if status.error or (not status.ready and status.version):
            return tr("Cần kiểm tra", "Needs attention")
        if status.ready:
            return tr("Đã cài", "Installed") if resource.installable else tr("Có sẵn", "Available")
        if status.partial:
            return tr("Tải dở", "Partial download")
        return tr("Chưa cài", "Missing") if resource.installable else tr("Chưa phát hiện", "Not detected")

    def _render_detail(self, key):
        tr = self._text
        detail = self.detail_content
        for widget in (*detail.winfo_children(), *self.detail_actions.winfo_children()):
            widget.destroy()
        self.detail_canvas.yview_moveto(0)

        def label(text, style="Panel.TLabel", *, gap=(0, 0)):
            widget = ttk.Label(detail, text=text, style=style, wraplength=224, justify="left")
            widget.pack(anchor="w", fill="x", pady=gap)
            widget.bind("<MouseWheel>", self._scroll_detail)

        def field(name, value, *, copyable=False):
            if not value:
                return
            label(name, "AddonStatus.TLabel", gap=(5, 0))
            if copyable:
                entry = ttk.Entry(detail, style="Manager.TEntry")
                entry.insert(0, str(value))
                entry.configure(state="readonly")
                entry.pack(fill="x")
                entry.bind("<MouseWheel>", self._scroll_detail)
            else:
                label(value)

        resource = self.resources.get(key)
        if resource is None:
            label(tr("Chọn tài nguyên để xem chi tiết.", "Select a resource to see its details."))
        else:
            status = self.statuses.get(key)
            label(self._status_label(resource, status),
                  "AddonReady.TLabel" if status and status.ready else "AddonStatus.TLabel")
            label(self._label_text(resource), "Group.TLabel", gap=(1, 3))
            field(tr("Dùng cho", "Used for"), self._description_text(resource))
            if status:
                field(tr("Vị trí", "Location"), status.path, copyable=True)
            field(tr("Nguồn", "Source"), getattr(resource, "source", None), copyable=True)
            field(tr("Phiên bản yêu cầu", "Expected version"), resource.expected_version)
            if resource.expected_version or (status and status.version):
                field(tr("Trên máy", "Installed version"), status.version if status and status.version else "—")
            if resource.download_size is not None:
                field(tr("Dung lượng tải", "Download size"), _format_size(resource.download_size))
            if status and status.partial:
                label(tr(f"Đã tải {_format_size(status.partial)}", f"Downloaded {_format_size(status.partial)}"))
                if resource.download_size:
                    ttk.Progressbar(detail, value=min(100, status.partial * 100 / resource.download_size)).pack(
                        fill="x", pady=(4, 1),
                    )
            if status and status.error:
                field(tr("Lỗi kiểm tra", "Check error"), " ".join(str(status.error).split()), copyable=True)
            self._render_actions(resource, status)

    def _scroll_detail(self, event):
        self.detail_canvas.yview_scroll(-int(event.delta / 120), "units")
        return "break"

    def _render_actions(self, resource, status):
        tr = self._text
        actions = self.detail_actions
        state = "disabled" if self.job is not None or self.changing else "normal"
        key = resource.item.key
        if status and not status.ready and resource.installable and not status.error:
            if resource.item.category == "library":
                caption = tr("Cài đặt", "Install")
            elif status.partial:
                caption = tr("Tiếp tục tải", "Resume")
            else:
                caption = tr("Tải", "Download")
            ttk.Button(actions, text=caption, style="Install.TButton", state=state, width=0,
                       command=lambda: self._install((resource.item,))).pack(side="left", padx=(0, 5))
        elif status and not status.ready and key == VC_REDIST_X64_KEY:
            ttk.Button(actions, text=tr("Mở trang tải", "Open download"), state=state, width=0,
                       command=lambda: webbrowser.open(resource.source)).pack(side="left", padx=(0, 5))
        ttk.Button(actions, text=tr("Kiểm tra", "Check"), state=state, width=0,
                   command=self._check).pack(side="left", padx=(0, 5))
        if (status and (status.ready or status.partial) and self.allow_remove
                and key not in self.quick_keys and status.removable):
            ttk.Button(actions, text=tr("Gỡ", "Remove"), state=state, width=0,
                       command=lambda: self._remove(resource)).pack(side="left")

    def _check(self):
        # Startup must see manual changes to every requirement before continuing.
        key = None if self.startup else self.selection.get(self.section)
        self._refresh(self._text("Đã kiểm tra tài nguyên.", "Resource check complete."), key=key)

    def _can_change(self):
        if self.job is not None or self.changing:
            return False
        if self.prepare_change is None:
            return True
        result = self.prepare_change()
        if isinstance(result, str) or not result:
            default = self._text(
                "Dừng Dịch trực tiếp trước khi cài hoặc gỡ mục.",
                "Stop live translation before installing or removing resources.",
            )
            self.feedback.configure(text=result or default)
            return False
        return True

    def _install_quick(self):
        self._install(self.catalog.quick_items, quick=True)

    def _install(self, items, *, quick=False):
        if not self._can_change():
            return
        self._save_groups()
        self.changing = True
        self._render_banner()
        self._render_detail(self.selection.get(self.section))
        message = None
        try:
            extra = {"lang": "EN" if self.english else "VI"} if "lang" in inspect.signature(run_setup).parameters else {}
            completed = run_setup(tuple(replace(item, optional=False) for item in items),
                                  parent=self.window, install_now=True, batch_progress=quick, allow_pause=True, **extra)
            if not completed:
                message = self._text("Cài đặt chưa hoàn tất.", "Installation did not finish.")
            elif not self.startup and any(item.key.startswith("main:") for item in items):
                message = self._text("Khởi động lại ứng dụng để dùng các thư viện vừa cài.",
                                     "Restart the app to use the newly installed libraries.")
        finally:
            self.changing = False
            self._refresh(message, focus_required=quick)

    def _remove(self, resource):
        tr = self._text
        name = self._label_text(resource)
        prompt = tr(f"Gỡ {name} khỏi máy? Bạn có thể tải lại sau.",
                    f"Remove {name} from this computer? You can download it again later.")
        if resource.item.key in self.required_keys:
            prompt += tr("\n\nCấu hình hiện tại sẽ cần tải lại model này để dịch.",
                         "\n\nThe current configuration will need this model downloaded again before translating.")
        approved = messagebox.askokcancel(
            tr("Gỡ tài nguyên", "Remove resource"), prompt, icon="warning", parent=self.window,
        )
        if not approved or not self._can_change():
            return
        self._save_groups()
        self.changing = True
        self.feedback.configure(text=tr(f"Đang gỡ {name}…", f"Removing {name}…"))

        def remove():
            try:
                if "english" in inspect.signature(resource.remove).parameters:
                    resource.remove(english=self.english)
                else:
                    resource.remove()
            except Exception as exc:
                return str(exc)
            return None

        def complete(error):
            self.changing = False
            self._refresh(error or tr(f"Đã gỡ {name}.", f"Removed {name}."))

        self._submit(remove, complete)
        self._render_banner()
        self._render_detail(self.selection.get(self.section))

    def _mark_initialized(self):
        try:
            self.catalog.mark_initialized()
        except OSError:
            _LOG.exception("Could not save setup state")
        self.first_run = False

    def _continue(self):
        if self.job is not None or self.missing_required or self.changing:
            return
        self._mark_initialized()
        self.accepted = True
        self.finish()

    def _close(self):
        if not self.changing:
            self.finish()

    def stop(self):
        if self.poll_timer is not None and self.window.winfo_exists():
            self.window.after_cancel(self.poll_timer)
        self.executor.shutdown(wait=False, cancel_futures=True)


def run_model_manager(catalog, *, parent=None, startup=False, lang="VI", allow_remove=True,
                      prepare_change=None) -> bool:
    """Open the resource manager, or pass startup when its requirements are ready."""
    if startup and not _scan(catalog.required).missing:
        try:
            catalog.mark_initialized()
        except OSError:
            _LOG.exception("Could not save setup state")
        return True

    previous_grab = None
    if parent is None:
        set_process_app_id()
        window = tk.Tk()
        finish = window.quit
        wait = window.mainloop
    else:
        previous_grab = parent.grab_current()
        window = tk.Toplevel(parent)
        window.transient(parent)
        closed = tk.BooleanVar(master=window)
        finish = lambda: closed.set(True)
        wait = lambda: window.wait_variable(closed)
        window.bind("<Destroy>", lambda event: finish() if event.widget == window else None)
    manager = None
    try:
        if parent is None:
            def fail_closed(exc_type, exc, traceback):
                _LOG.error("Model manager failed", exc_info=(exc_type, exc, traceback))
                finish()

            window.report_callback_exception = fail_closed
        manager = _ModelManager(window, catalog, startup=startup, lang=lang, allow_remove=allow_remove,
                                prepare_change=prepare_change, finish=finish)
        if parent is not None:
            window.grab_set()
        wait()
        return manager.accepted
    finally:
        if manager is not None:
            manager.stop()
        if window.winfo_exists():
            window.destroy()
        if previous_grab is not None and previous_grab.winfo_exists():
            previous_grab.grab_set()
