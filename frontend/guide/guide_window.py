import tkinter as tk

import customtkinter as ctk
from PIL import Image, ImageTk

from core.config import APP_ICON_PATH, ASSETS_DIR
from frontend.guide.guide_content import GUIDE_TEXT, HARDWARE_ROWS
from frontend.windows_shell import set_dark_title_bar


BACKGROUND = "#1e1e2e"
SURFACE = "#232336"
BORDER = "#393b53"
TEXT = "#cdd6f4"
MUTED = "#a6adc8"
SELECTED = "#293752"


class GuideWindow(tk.Toplevel):
    def __init__(self, parent, lang):
        super().__init__(parent, background=BACKGROUND)
        self.withdraw()
        self.transient(parent)
        self.iconbitmap(str(APP_ICON_PATH))
        self.texts = GUIDE_TEXT[lang]
        self.title(self.texts["title"])
        self.bind("<Escape>", lambda _event: self.destroy())
        self.bind("<MouseWheel>", self._scroll)
        self.chapter_bodies = []
        self.chapter_buttons = []
        self._paragraphs = []
        self._open_chapter = None

        header = tk.Frame(self, background=BACKGROUND)
        header.pack(fill="x", padx=20, pady=(15, 12))
        with Image.open(ASSETS_DIR / "guide-transparent.png") as icon:
            self._book = ImageTk.PhotoImage(icon.resize((30, 30), Image.Resampling.LANCZOS), master=self)
        tk.Label(header, image=self._book, background=SELECTED, padx=5, pady=5).pack(side="left", padx=(0, 12))
        heading = tk.Frame(header, background=BACKGROUND)
        heading.pack(side="left")
        self._label(heading, self.texts["title"], background=BACKGROUND, size=16, bold=True).pack(anchor="w")
        self._label(heading, self.texts["subtitle"], background=BACKGROUND, color=MUTED).pack(anchor="w")

        viewport = tk.Frame(self, background=BACKGROUND)
        viewport.pack(fill="both", expand=True, padx=(16, 12))
        self._canvas = tk.Canvas(viewport, background=BACKGROUND, highlightthickness=0)
        scrollbar = ctk.CTkScrollbar(
            viewport, orientation="vertical", command=self._canvas.yview, width=13,
            bg_color=BACKGROUND, fg_color=BACKGROUND, button_color="#525774", button_hover_color="#686e8e",
        )
        self._canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)
        self._sections = tk.Frame(self._canvas, background=BACKGROUND)
        self._canvas_item = self._canvas.create_window(0, 0, anchor="nw", window=self._sections)
        self._canvas.bind("<Configure>", self._resize_content)
        self._sections.bind("<Configure>", self._update_scroll_area)

        for index, (title, blocks) in enumerate(self.texts["chapters"]):
            self._add_chapter(index, title, blocks)

        footer = tk.Frame(self, background=BACKGROUND)
        footer.pack(fill="x", padx=20, pady=12)
        self.close_button = self._button(footer, self.texts["close"], self.destroy)
        self.close_button.pack(side="right", ipadx=14)

        self._toggle_chapter(0, scroll=False)
        self._position(parent)
        self.bind("<Map>", self._activate)
        self.deiconify()

    def _position(self, parent):
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        width = min(670, screen_width - 32)
        height = min(620, screen_height - 84)
        self.minsize(min(width, 490), min(height, 380))
        x = parent.winfo_rootx() + (parent.winfo_width() - width) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - height) // 2
        x = max(0, min(x, screen_width - width - 16))
        y = max(0, min(y, screen_height - height - 48))
        self.geometry(f"{width}x{height}+{x}+{y}")

    def _activate(self, event):
        if event.widget is self:
            set_dark_title_bar(self)
            self.grab_set()
            self.chapter_buttons[0].focus_set()

    def _label(self, parent, text, *, background=SURFACE, color=TEXT, size=10, bold=False):
        return tk.Label(
            parent, text=text, background=background, foreground=color, anchor="w", justify="left",
            font=("Segoe UI", size, "bold" if bold else "normal"),
        )

    def _button(self, parent, text, command):
        button = tk.Button(
            parent, text=text, command=command, anchor="w", cursor="hand2",
            background=SURFACE, activebackground="#34496a", foreground=TEXT,
            activeforeground="#edf1fd", highlightbackground=BORDER, highlightcolor="#89b4fa",
            highlightthickness=1, borderwidth=0, relief="flat", padx=10, pady=6,
            font=("Segoe UI", 10, "bold"),
        )
        button.bind("<Return>", lambda _event: button.invoke())
        return button

    def _add_chapter(self, index, title, blocks):
        card = tk.Frame(self._sections, background=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="x", padx=(0, 5), pady=(0, 7))
        button = self._button(card, f"▸  {title}", lambda: self._toggle_chapter(index))
        button.pack(fill="x")
        body = tk.Frame(card, background=SURFACE)
        self.chapter_buttons.append(button)
        self.chapter_bodies.append(body)

        if blocks is None:
            self._add_hardware_table(body)
            return
        for heading, paragraph in blocks:
            self._label(body, heading, bold=True).pack(fill="x", pady=(0, 2))
            self._add_paragraph(body, paragraph)

    def _add_paragraph(self, parent, text, *, color=TEXT):
        label = self._label(parent, text, color=color)
        label.pack(fill="x", pady=(0, 8))
        self._paragraphs.append(label)

    def _add_hardware_table(self, parent):
        table = tk.Frame(parent, background=BORDER, padx=1, pady=1)
        table.pack(fill="x", pady=(0, 6))
        table.grid_columnconfigure(1, weight=1)
        rows = [self.texts["hardware_headings"]]
        rows.extend((preset, model, ram, vram or self.texts["cpu"]) for preset, model, ram, vram in HARDWARE_ROWS)
        for row_index, row in enumerate(rows):
            background = SELECTED if row_index == 0 else SURFACE
            for column, text in enumerate(row):
                cell = self._label(table, text, background=background, size=9, bold=row_index == 0 or column == 0)
                cell.configure(padx=5, pady=3)
                cell.grid(row=row_index, column=column, sticky="nsew", padx=(0, 1), pady=(0, 1))
        self._add_paragraph(parent, self.texts["hardware_note"], color=MUTED)

    def _toggle_chapter(self, index, *, scroll=True):
        old_index = self._open_chapter
        if old_index is not None:
            self.chapter_bodies[old_index].pack_forget()
            old_title = self.texts["chapters"][old_index][0]
            self.chapter_buttons[old_index].configure(text=f"▸  {old_title}", background=SURFACE)
        self._open_chapter = None
        if old_index != index:
            self._open_chapter = index
            self.chapter_bodies[index].pack(fill="x", padx=12, pady=(8, 4))
            title = self.texts["chapters"][index][0]
            self.chapter_buttons[index].configure(text=f"▾  {title}", background=SELECTED)
        if scroll:
            self.update_idletasks()
            row = self.chapter_buttons[index].master
            self._canvas.yview_moveto(row.winfo_y() / max(1, self._sections.winfo_height()))

    def _resize_content(self, event):
        self._canvas.itemconfigure(self._canvas_item, width=event.width)
        for paragraph in self._paragraphs:
            paragraph.configure(wraplength=max(1, event.width - 34))

    def _update_scroll_area(self, _event):
        self._canvas.configure(scrollregion=self._canvas.bbox(self._canvas_item))

    def _scroll(self, event):
        steps = max(1, abs(event.delta) // 120)
        self._canvas.yview_scroll(-steps if event.delta > 0 else steps, "units")
        return "break"
