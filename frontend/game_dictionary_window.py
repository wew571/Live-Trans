"""Edit a game's confirmed spelling and OCR variants."""

from tkinter import BooleanVar, messagebox

import customtkinter as ctk

from core.config import APP_ICON_PATH
from core.live_game_dictionary import GameTerm


LABELS = {
    "VI": {
        "title": "Từ điển game", "profile": "Từ điển", "none": "Không chọn từ điển",
        "new": "Từ điển mới", "game": "Tên game", "desktop": "Dùng từ điển đã chọn cho vùng desktop",
        "source": "Chữ OCR gốc", "target": "Cách viết mong muốn", "scope": "Phạm vi",
        "speaker": "Tên người nói", "dialogue": "Lời thoại", "both": "Tên và lời thoại",
        "variants": "Biến thể OCR đã xác nhận (mỗi dòng một biến thể)",
        "add": "Mục mới", "save": "Lưu", "delete": "Xóa mục", "close": "Đóng",
        "delete_prompt": "Xóa mục từ đã chọn?", "edit_speaker": "Sửa tên",
        "include_dialogue": "Cũng áp dụng cho lời thoại", "cancel": "Hủy",
        "desktop_active": "Đang dùng cho desktop", "select_dictionary": "Chọn từ điển game để lưu cách viết.",
        "usage": "Áp dụng cho OCR văn bản → Qwen.",
        "enabled": "Bật từ điển game",
    },
    "EN": {
        "title": "Game dictionary", "profile": "Dictionary", "none": "No dictionary selected",
        "new": "New dictionary", "game": "Game name", "desktop": "Use selected dictionary for desktop capture",
        "source": "Original OCR text", "target": "Preferred spelling", "scope": "Scope",
        "speaker": "Speaker name", "dialogue": "Dialogue", "both": "Speaker name and dialogue",
        "variants": "Confirmed OCR variants (one per line)",
        "add": "New term", "save": "Save", "delete": "Delete term", "close": "Close",
        "delete_prompt": "Delete the selected term?", "edit_speaker": "Edit name",
        "include_dialogue": "Also apply to dialogue", "cancel": "Cancel",
        "desktop_active": "In use for desktop capture", "select_dictionary": "Select a game dictionary to save this spelling.",
        "usage": "Applies to text OCR → Qwen.",
        "enabled": "Enable game dictionary",
    },
}


class _DictionaryDialog(ctk.CTkToplevel):
    def __init__(self, parent, title):
        super().__init__(parent)
        self.title(title)
        self.iconbitmap(str(APP_ICON_PATH))
        self.attributes("-topmost", True)
        self._previous_grab = self.grab_current()
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda _event: self.destroy())
        self.status = ctk.CTkLabel(self, text="", text_color="#f38ba8", wraplength=535)

    def show(self, *, modal=True):
        self.update_idletasks()
        self.lift()
        if modal:
            self.grab_set()
        self.focus_force()

    def destroy(self):
        super().destroy()
        if self._previous_grab is not None and self._previous_grab.winfo_exists():
            self._previous_grab.grab_set()


class GameDictionaryWindow(_DictionaryDialog):
    def __init__(self, parent, language, catalog, active_id, desktop_id, load, create, select_desktop, changed):
        self.texts = texts = LABELS[language]
        super().__init__(parent, texts["title"])
        self.geometry("600x580")
        self.minsize(540, 500)
        self._catalog = dict(catalog)
        self._load = load
        self._create = create
        self._select_desktop = select_desktop
        self._changed = changed
        self._desktop_id = desktop_id
        self._dictionary = None
        self._game_id = None
        self._editing = None

        top = ctk.CTkFrame(self)
        top.pack(fill="x", padx=12, pady=(12, 5))
        ctk.CTkLabel(top, text=texts["usage"], anchor="w").pack(fill="x", padx=8)
        profiles = ctk.CTkFrame(top, fg_color="transparent")
        profiles.pack(fill="x", padx=8, pady=(0, 5))
        self.profile_menu = ctk.CTkOptionMenu(profiles, values=[texts["none"]], command=self._choose_profile)
        self.profile_menu.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(profiles, text=texts["desktop"], command=self._use_for_desktop).pack(side="right")
        self.profile_status = ctk.CTkLabel(top, text="", anchor="w")
        self.profile_status.pack(fill="x", padx=8)
        new_profile = ctk.CTkFrame(top, fg_color="transparent")
        new_profile.pack(fill="x", padx=8, pady=5)
        self.profile_name = ctk.CTkEntry(new_profile, placeholder_text=texts["game"])
        self.profile_name.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(new_profile, text=texts["new"], command=self._create_profile).pack(side="right")

        self.rows = ctk.CTkScrollableFrame(self, height=110)
        self.rows.pack(fill="both", expand=True, padx=12, pady=5)
        fields = ctk.CTkFrame(self)
        fields.pack(fill="x", padx=12, pady=5)
        fields.columnconfigure(1, weight=1)
        self.source = self._add_field(fields, "source", 0)
        self.target = self._add_field(fields, "target", 1)
        self._scopes = {texts[key]: key for key in ("speaker", "dialogue", "both")}
        ctk.CTkLabel(fields, text=texts["scope"]).grid(row=2, column=0, padx=8, sticky="w")
        self.scope = ctk.CTkOptionMenu(fields, values=list(self._scopes))
        self.scope.grid(row=2, column=1, padx=8, pady=3, sticky="ew")
        ctk.CTkLabel(fields, text=texts["variants"]).grid(row=3, column=0, columnspan=2, padx=8, sticky="w")
        self.variants = ctk.CTkTextbox(fields, height=60)
        self.variants.grid(row=4, column=0, columnspan=2, padx=8, pady=(0, 6), sticky="ew")

        self.status.pack(fill="x", padx=12)
        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.pack(fill="x", padx=12, pady=(0, 12))
        ctk.CTkButton(actions, text=texts["add"], width=95, command=self._clear_form).pack(side="left")
        self.delete_button = ctk.CTkButton(actions, text=texts["delete"], width=95, command=self._delete)
        self.delete_button.pack(side="left", padx=6)
        ctk.CTkButton(actions, text=texts["close"], width=95, command=self.destroy).pack(side="right")
        self.save_button = ctk.CTkButton(actions, text=texts["save"], width=95, command=self._save)
        self.save_button.pack(side="right", padx=6)
        self._update_profiles(active_id or desktop_id)

    def _add_field(self, parent, label, row):
        ctk.CTkLabel(parent, text=self.texts[label]).grid(row=row, column=0, padx=8, sticky="w")
        entry = ctk.CTkEntry(parent)
        entry.grid(row=row, column=1, padx=8, pady=3, sticky="ew")
        return entry

    def _update_profiles(self, active_id):
        choices = {self.texts["none"]: None}
        for game_id, title in sorted(self._catalog.items(), key=lambda entry: entry[1].casefold()):
            label = title if title not in choices else f"{title} ({game_id[-8:]})"
            choices[label] = game_id
        self._choices = choices
        self.profile_menu.configure(values=list(choices))
        label = next((label for label, game_id in choices.items() if game_id == active_id), self.texts["none"])
        self.profile_menu.set(label)
        self._choose_profile(label)

    def _choose_profile(self, label):
        game_id = self._choices[label]
        try:
            dictionary = self._load(game_id, self._catalog[game_id]) if game_id is not None else None
        except (OSError, ValueError) as error:
            prior = next(label for label, value in self._choices.items() if value == self._game_id)
            self.profile_menu.set(prior)
            self.status.configure(text=str(error))
            return
        self._game_id = game_id
        self._dictionary = dictionary
        self._render_rows()
        self._show_desktop_status()

    def _show_desktop_status(self):
        active = self._game_id is not None and self._desktop_id == self._game_id
        self.profile_status.configure(text=self.texts["desktop_active"] if active else "")

    def _create_profile(self):
        try:
            game_id, label = self._create(self.profile_name.get().strip())
        except (OSError, ValueError) as error:
            self.status.configure(text=str(error))
            return
        self.profile_name.delete(0, "end")
        self._catalog[game_id] = label
        self._update_profiles(game_id)

    def _use_for_desktop(self):
        try:
            self._select_desktop(self._game_id)
        except (OSError, ValueError) as error:
            self.status.configure(text=str(error))
            return
        self._desktop_id = self._game_id
        # Selection can start a new session that owns the active dictionary instance.
        self._choose_profile(self.profile_menu.get())

    def _render_rows(self):
        for row in self.rows.winfo_children():
            row.destroy()
        if self._dictionary is not None:
            for entry in self._dictionary.entries:
                ctk.CTkButton(
                    self.rows, text=f"{entry.source} → {entry.target}  ·  {self.texts[entry.scope]}",
                    anchor="w", command=lambda term=entry: self._edit(term),
                ).pack(fill="x", pady=2)
        self._clear_form()

    def _clear_form(self):
        self._edit(None)

    def _edit(self, term):
        self._editing = term
        for field, value in ((self.source, term.source if term else ""), (self.target, term.target if term else "")):
            field.delete(0, "end")
            field.insert(0, value)
        self.scope.set(self.texts[term.scope if term else "speaker"])
        self.variants.delete("1.0", "end")
        if term is not None:
            self.variants.insert("1.0", "\n".join(term.variants))
        self.delete_button.configure(state="normal" if term is not None else "disabled")
        self.save_button.configure(state="normal" if self._dictionary is not None else "disabled")
        self.status.configure(text="")

    def _save(self):
        if self._dictionary is None:
            return
        try:
            variants = tuple(line.strip() for line in self.variants.get("1.0", "end").splitlines() if line.strip())
            term = GameTerm(self.source.get(), self.target.get(), self._scopes[self.scope.get()], variants)
            entries = list(self._dictionary.entries)
            if self._editing is None:
                entries.append(term)
            else:
                entries[entries.index(self._editing)] = term
            self._replace(entries)
        except (OSError, ValueError) as error:
            self.status.configure(text=str(error))

    def _delete(self):
        if self._editing is not None and messagebox.askyesno(
            self.texts["delete"], self.texts["delete_prompt"], parent=self,
        ):
            try:
                self._replace([entry for entry in self._dictionary.entries if entry != self._editing])
            except (OSError, ValueError) as error:
                self.status.configure(text=str(error))

    def _replace(self, entries):
        self._dictionary.replace(entries)
        self._changed(self._dictionary)
        self._render_rows()


class SpeakerLabelWindow(_DictionaryDialog):
    def __init__(self, parent, language, line, save):
        texts = LABELS[language]
        super().__init__(parent, texts["edit_speaker"])
        self.geometry("460x250")
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=14, pady=(12, 0))
        ctk.CTkLabel(content, text=texts["source"], anchor="w").pack(fill="x")
        source = ctk.CTkEntry(content)
        source.insert(0, line.source)
        source.configure(state="readonly")
        source.pack(fill="x")
        ctk.CTkLabel(content, text=texts["target"], anchor="w").pack(fill="x")
        self.target = ctk.CTkEntry(content)
        self.target.insert(0, line.translation)
        self.target.pack(fill="x")
        self.include_dialogue = BooleanVar(self, value=False)
        ctk.CTkCheckBox(content, text=texts["include_dialogue"], variable=self.include_dialogue).pack(anchor="w", pady=10)
        self.status.pack(fill="x", padx=12)
        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.pack(fill="x", padx=12, pady=(0, 12))

        def submit():
            try:
                save(self.target.get(), self.include_dialogue.get())
            except (OSError, ValueError) as error:
                self.status.configure(text=str(error))
            else:
                self.destroy()

        ctk.CTkButton(actions, text=texts["cancel"], width=95, command=self.destroy).pack(side="left")
        self.save_button = ctk.CTkButton(actions, text=texts["save"], width=95, command=submit)
        self.save_button.pack(side="right")
        self.bind("<Return>", lambda _event: submit())
