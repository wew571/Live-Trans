import tkinter as tk

import customtkinter as ctk
from PIL import Image, ImageTk

from core.config import APP_ICON_PATH, ASSETS_DIR
from frontend.guide.guide_content import GUIDE_TEXT, HARDWARE_ROWS
from frontend.seasonal import Backdrop, SAKURA
from frontend.windows_shell import set_dark_title_bar


BACKGROUND = "#241830"
SURFACE = "#302039"
BORDER = "#61435a"
TEXT = "#fff2f7"
MUTED = "#a6adc8"
SELECTED = "#723955"


ILLUSTRATIONS = (
    ("flash", "area", "start"),
    ("mode0", "mode1", "mode2", "hook"),
    ("hook", "game", "stream"),
)


class Steps(tk.Canvas):
    """Reflow the localized text beside real control captures at the current DPI."""

    def __init__(self, parent, lang, blocks, pictures):
        super().__init__(parent, width=1, height=1, bg=SURFACE, highlightthickness=0)
        self.rows = []
        for (heading, body), picture in zip(blocks, pictures):
            path = ASSETS_DIR / "guide" / f"{lang.lower()}_{picture}.png"
            with Image.open(path) as source:
                image = ImageTk.PhotoImage(source, master=self)
            self.rows.append((heading, body, image))
        self.bind("<Configure>", self._layout)

    def _layout(self, event):
        if event.width < 20:
            return
        self.delete("step")
        narrow = event.width < 530
        text_width = event.width - (30 if narrow else 254)
        y = 0
        for heading, body, picture in self.rows:
            title = self.create_text(14, y+12, text=heading, width=text_width, anchor="nw",
                                     font=("Segoe UI", 11, "bold"), fill="#ffcee2", tags="step")
            paragraph = self.create_text(14, self.bbox(title)[3]+4, text=body, width=text_width,
                                         anchor="nw", font=("Segoe UI", 10), fill=TEXT, tags="step")
            bottom = self.bbox(paragraph)[3]+12
            if narrow:
                self.create_image(14, bottom, image=picture, anchor="nw", tags="step")
                bottom += picture.height()+12
            else:
                bottom = max(bottom, y+picture.height()+18)
                self.create_image(event.width-122, (y+bottom)//2, image=picture, tags="step")
            y = bottom
            self.create_line(14, y-1, event.width-14, y-1, fill="#89667c", tags="step")
        if int(self.cget("height")) != y:
            self.configure(height=y)


class GuideWindow(tk.Toplevel):
    def __init__(self, parent, lang):
        super().__init__(parent, background=BACKGROUND)
        self.withdraw()
        self.transient(parent)
        self.iconbitmap(str(APP_ICON_PATH))
        self.lang = lang
        self._theme = Backdrop(self, SAKURA)
        self._theme.add(self, 0.46)
        self.texts = GUIDE_TEXT[lang]
        self.title(self.texts["title"])
        self.bind("<Escape>", lambda _event: self.destroy())
        self.bind("<MouseWheel>", self._scroll)
        self.chapter_bodies = []
        self.chapter_buttons = []
        self._paragraphs = []
        self._open_chapter = None

        header = tk.Canvas(self, height=64, bd=0, highlightthickness=0, bg=BACKGROUND)
        header.pack(fill="x", pady=(0, 10))
        self._theme.add(header, 0.66)
        with Image.open(ASSETS_DIR / "guide-transparent.png") as icon:
            self._book = ImageTk.PhotoImage(icon.resize((30, 30), Image.Resampling.LANCZOS), master=self)
        header.create_image(34, 32, image=self._book)
        header.create_text(64, 22, text=self.texts["title"], fill=TEXT, anchor="w",
                           font=("Segoe UI", -22, "bold"))
        header.create_text(64, 46, text=self.texts["subtitle"], fill=TEXT, anchor="w",
                           font=("Segoe UI", -13))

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
        self._theme.add(self._sections, 0.55)
        self._canvas_item = self._canvas.create_window(0, 0, anchor="nw", window=self._sections)
        self._canvas.bind("<Configure>", self._resize_content)
        self._sections.bind("<Configure>", self._update_scroll_area)

        for index, (title, blocks) in enumerate(self.texts["chapters"]):
            self._add_chapter(index, title, blocks)

        footer = tk.Frame(self, background=BACKGROUND)
        self._theme.add(footer, 0.46)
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
            background=SURFACE, activebackground="#56314c", foreground=TEXT,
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
        if index < len(ILLUSTRATIONS):
            pictures = ILLUSTRATIONS[index]
            steps = Steps(body, self.lang, blocks, pictures)
            steps.pack(fill="x")
            self._theme.add(steps, 0.71)
            blocks = blocks[len(pictures):]
        if index == 3:
            with Image.open(ASSETS_DIR / "guide" / f"{self.lang.lower()}_setup.png") as image:
                self._manager = ImageTk.PhotoImage(image, master=self)
            tk.Label(body, image=self._manager, background=SURFACE).pack(anchor="w", pady=4)
        for number, (heading, paragraph) in enumerate(blocks):
            self._detail(body, heading, paragraph, expanded=number == 0 and index != 2)

    def _detail(self, body, heading, paragraph, *, expanded):
        text = self._label(body, paragraph)
        self._paragraphs.append(text)

        def toggle():
            if text.winfo_manager():
                text.pack_forget()
                button.configure(text="＋  " + heading)
            else:
                text.pack(after=button, fill="x", padx=6, pady=(2, 8))
                button.configure(text="−  " + heading)

        button = self._button(body, "＋  " + heading, toggle)
        button.configure(foreground="#ffc8de", wraplength=390, justify="left")
        button.pack(fill="x", pady=2)
        if expanded:
            toggle()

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
            paragraph.configure(wraplength=max(1, event.width - 54))

    def _update_scroll_area(self, _event):
        self._canvas.configure(scrollregion=self._canvas.bbox(self._canvas_item))

    def _scroll(self, event):
        steps = max(1, abs(event.delta) // 120)
        self._canvas.yview_scroll(-steps if event.delta > 0 else steps, "units")
        return "break"
