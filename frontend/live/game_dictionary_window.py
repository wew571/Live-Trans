"""Edit a game's confirmed spelling and OCR variants."""

from tkinter import BooleanVar, messagebox

import customtkinter as ctk

from core.config import APP_ICON_PATH
from core.game.live_game_dictionary import SpeakerListError, desktop_game_id
from core.game.live_game_script import ScriptListError


LABELS = {
    "VI": {
        "title": "Từ điển game", "profile": "Từ điển đang sửa", "none": "Chọn từ điển",
        "new": "Tạo từ điển", "game": "Tên từ điển", "desktop": "Dùng từ điển này",
        "clear_desktop": "Bỏ dùng từ điển",
        "delete_profile": "Xóa từ điển", "delete_profile_prompt": "Xóa “{name}” và tất cả tên trong từ điển này?",
        "profile_deleted": "Đã xóa từ điển “{name}”.",
        "source": "Chữ OCR gốc", "target": "Cách viết mong muốn",
        "save": "Lưu", "edit_speaker": "Sửa tên",
        "include_dialogue": "Cũng áp dụng cho lời thoại", "cancel": "Hủy",
        "desktop_active": "Đang dùng cho vùng màn hình", "desktop_inactive": "Chưa dùng cho vùng màn hình",
        "window_active": "Đang dùng cho cửa sổ game", "window_inactive": "Chưa dùng cho cửa sổ game này",
        "select_dictionary": "Chọn từ điển game để lưu cách viết.",
        "enabled": "Bật từ điển game",
        "entries": "Tên và biệt danh", "format": "Mỗi dòng nhập tên gốc = tên muốn hiển thị.",
        "save_list": "Lưu từ điển", "list_saved": "Đã lưu {count} cách viết vào “{name}”.",
        "no_profile": "Chọn hoặc tạo từ điển.",
        "empty_profile": "Nhập tên từ điển.", "duplicate_profile": "Tên từ điển này đã có.",
        "separator": "Dòng {line} thiếu dấu =.",
        "empty": "Dòng {line} cần có tên ở hai bên dấu =.",
        "duplicate": "Dòng {line} trùng với tên gốc hoặc biến thể OCR đã có.",
    },
    "EN": {
        "title": "Game dictionary", "profile": "Dictionary being edited", "none": "Choose a dictionary",
        "new": "Create dictionary", "game": "Dictionary name", "desktop": "Use this dictionary",
        "clear_desktop": "Clear selection",
        "delete_profile": "Delete dictionary", "delete_profile_prompt": "Delete “{name}” and all its names?",
        "profile_deleted": "Deleted “{name}”.",
        "source": "Original OCR text", "target": "Preferred spelling",
        "save": "Save", "edit_speaker": "Edit name",
        "include_dialogue": "Also apply to dialogue", "cancel": "Cancel",
        "desktop_active": "In use for screen capture", "desktop_inactive": "Not in use for screen capture",
        "window_active": "In use for the game window", "window_inactive": "Not in use for this game window",
        "select_dictionary": "Select a game dictionary to save this spelling.",
        "enabled": "Enable game dictionary",
        "entries": "Names and nicknames", "format": "Enter original name = preferred spelling, one per line.",
        "save_list": "Save dictionary", "list_saved": "Saved {count} entries to “{name}”.",
        "no_profile": "Choose or create a dictionary.",
        "empty_profile": "Enter a dictionary name.", "duplicate_profile": "This dictionary name is already in use.",
        "separator": "Line {line} is missing the = sign.",
        "empty": "Line {line} needs a name on both sides of =.",
        "duplicate": "Line {line} duplicates a name or an existing OCR variant.",
    },
}

SCRIPT_LABELS = {
    "VI": {
        "title": "Kịch bản", "profile": "Kịch bản đang sửa", "none": "Chọn kịch bản",
        "new": "Tạo kịch bản", "game": "Tên kịch bản", "desktop": "Dùng kịch bản này",
        "clear_desktop": "Bỏ dùng kịch bản",
        "delete_profile": "Xóa kịch bản",
        "delete_profile_prompt": "Xóa “{name}” và tất cả câu thoại trong kịch bản này?",
        "profile_deleted": "Đã xóa kịch bản “{name}”.",
        "cancel": "Hủy",
        "desktop_active": "Đang dùng cho vùng màn hình", "desktop_inactive": "Chưa dùng cho vùng màn hình",
        "window_active": "Đang dùng cho game này", "window_inactive": "Chưa dùng cho game này",
        "enabled": "Bật kịch bản",
        "entries": "Danh sách câu thoại",
        "format": "Mỗi dòng nhập câu gốc = câu dịch mong muốn. Dùng \\n để xuống dòng.",
        "save_list": "Lưu kịch bản", "list_saved": "Đã lưu {count} câu thoại vào “{name}”.",
        "no_profile": "Chọn hoặc tạo kịch bản.",
        "empty_profile": "Nhập tên kịch bản.", "duplicate_profile": "Tên kịch bản này đã có.",
        "separator": "Dòng {line} thiếu dấu =.",
        "empty": "Dòng {line} cần có nội dung ở hai bên dấu =.",
        "duplicate": "Dòng {line} trùng với câu gốc đã có.",
    },
    "EN": {
        "title": "Script", "profile": "Script being edited", "none": "Choose a script",
        "new": "Create script", "game": "Script name", "desktop": "Use this script",
        "clear_desktop": "Clear selection",
        "delete_profile": "Delete script",
        "delete_profile_prompt": "Delete “{name}” and all its lines?",
        "profile_deleted": "Deleted “{name}”.",
        "cancel": "Cancel",
        "desktop_active": "In use for screen capture", "desktop_inactive": "Not in use for screen capture",
        "window_active": "In use for this game", "window_inactive": "Not in use for this game",
        "enabled": "Enable script",
        "entries": "Dialogue lines",
        "format": "Enter original line = replacement, one per line. Use \\n for line breaks.",
        "save_list": "Save script", "list_saved": "Saved {count} lines to “{name}”.",
        "no_profile": "Choose or create a script.",
        "empty_profile": "Enter a script name.", "duplicate_profile": "This script name is already in use.",
        "separator": "Line {line} is missing the = sign.",
        "empty": "Line {line} needs text on both sides of =.",
        "duplicate": "Line {line} duplicates an existing source line.",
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
    def __init__(self, parent, language, catalog, active_id, desktop_id, load, create, select_desktop, changed,
                 *, delete_profile, window_capture=False,
                 labels=None, read_list=None, write_list=None, error_type=SpeakerListError, appearance=None):
        self.texts = texts = LABELS[language] if labels is None else labels
        super().__init__(parent, texts["title"])
        self.geometry("490x525")
        self.minsize(440, 460)
        self.configure(fg_color="#181825")
        self._appearance = appearance
        self._catalog = dict(catalog)
        self._load = load
        self._create = create
        self._select_desktop = select_desktop
        self._changed = changed
        self._delete_profile_data = delete_profile
        self._read_list = (lambda item: item.speaker_list_text()) if read_list is None else read_list
        self._write_list = (lambda item, text: item.replace_speaker_list(text)) if write_list is None else write_list
        self._error_type = error_type
        self._desktop_id = desktop_id
        self._window_capture = window_capture
        self._window_id = active_id if window_capture else None
        self._dictionary = None
        self._game_id = None
        self._drafts = {}
        self._saved_text = ""
        self._create_dialog = None

        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=18, pady=14)
        self._content = content
        self._profile_heading = ctk.CTkLabel(content, text=texts["profile"], font=ctk.CTkFont(weight="bold"))
        self._profile_heading.pack(anchor="w")
        profiles = ctk.CTkFrame(content, fg_color="transparent")
        profiles.pack(fill="x", pady=(2, 4))
        self.profile_menu = ctk.CTkOptionMenu(profiles, values=[texts["none"]], command=self._choose_profile)
        self.profile_menu.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.create_button = ctk.CTkButton(
            profiles, text=texts["new"], command=self._open_create_profile,
            fg_color="#28384d", hover_color="#344962",
        )
        self.create_button.pack(side="right")

        usage = ctk.CTkFrame(content, fg_color="transparent")
        usage.pack(fill="x", pady=(0, 9))
        self.profile_status = ctk.CTkLabel(usage, text="", text_color="#bac2de", anchor="w")
        self.profile_status.pack(side="left")
        self.desktop_button = ctk.CTkButton(
            usage, text=texts["desktop"], command=self._use_for_desktop,
            fg_color="transparent", hover_color="#28384d",
        )

        self._entries_heading = ctk.CTkLabel(content, text=texts["entries"], font=ctk.CTkFont(weight="bold"))
        self._entries_heading.pack(anchor="w")
        self._format_label = ctk.CTkLabel(
            content, text=texts["format"], text_color="#bac2de", wraplength=400, justify="left",
        )
        self._format_label.pack(anchor="w", pady=(0, 4))
        self.entries_box = ctk.CTkTextbox(
            content, height=200, wrap="none", border_width=1, undo=True,
            padx=6, pady=6, spacing1=2, spacing3=3,
        )
        self.entries_box.pack(fill="both", expand=True)

        actions = ctk.CTkFrame(content, fg_color="transparent")
        actions.pack(side="bottom", fill="x", pady=(10, 0))
        self.delete_profile_button = ctk.CTkButton(
            actions, text=texts["delete_profile"], command=self._delete_profile,
            fg_color="#613344", hover_color="#783e54",
        )
        self.delete_profile_button.pack(side="left", padx=(0, 8))
        self.save_button = ctk.CTkButton(actions, text=texts["save_list"], command=self._save)
        self.save_button.pack(side="right", fill="x", expand=True)

        if appearance is not None:
            self._apply_appearance(appearance)

        self._update_profiles(active_id if window_capture else active_id or desktop_id)

    def _apply_appearance(self, appearance):
        for label in (self._profile_heading, self._entries_heading):
            label.configure(text_color=appearance.ink)
        self.profile_menu.configure(
            fg_color=appearance.control, button_color=appearance.hover,
            button_hover_color=appearance.selected, dropdown_hover_color=appearance.control,
            text_color=appearance.ink,
        )
        self.create_button.configure(fg_color=appearance.surface, hover_color=appearance.hover, text_color=appearance.ink)
        self.desktop_button.configure(hover_color=appearance.hover, text_color=appearance.ink)
        self.entries_box.configure(
            fg_color="#20202e", border_color=appearance.border,
            scrollbar_button_color=appearance.control, scrollbar_button_hover_color=appearance.hover,
        )
        self.save_button.configure(fg_color=appearance.control, hover_color=appearance.hover, text_color=appearance.ink)

    def show_message(self, message="", *, success=False):
        if message:
            self.status.configure(text=message, text_color="#a6e3a1" if success else "#f38ba8")
            if not self.status.winfo_manager():
                self.status.pack(in_=self._content, side="bottom", fill="x", pady=(6, 0))
        else:
            self.status.pack_forget()
            self.status.configure(text="")

    def _update_profiles(self, game_id):
        choices = {self.texts["none"]: None}
        for key, title in sorted(self._catalog.items(), key=lambda entry: entry[1].casefold()):
            label = title if title not in choices else f"{title} ({key[-8:]})"
            choices[label] = key
        self._choices = choices
        self.profile_menu.configure(values=list(choices))
        self._choose_profile(self._label_for(game_id))

    def _label_for(self, game_id):
        return next((label for label, key in self._choices.items() if key == game_id), self.texts["none"])

    def _choose_profile(self, label):
        game_id = self._choices[label]
        try:
            dictionary = self._load(game_id, self._catalog[game_id]) if game_id is not None else None
        except (OSError, ValueError) as error:
            self.profile_menu.set(self._label_for(self._game_id))
            self.show_message(str(error))
            return
        if self._game_id is not None:
            draft = self.entries_box.get("1.0", "end-1c")
            if draft != self._saved_text:
                self._drafts[self._game_id] = draft
            else:
                self._drafts.pop(self._game_id, None)
        self._game_id = game_id
        self._dictionary = dictionary
        self.profile_menu.set(label)
        self.show_message()
        self._display_list()
        self._show_usage()

    def _display_list(self):
        dictionary = self._dictionary
        self._saved_text = self._read_list(dictionary) if dictionary is not None else ""
        self.entries_box.configure(state="normal")
        self.entries_box.delete("1.0", "end")
        draft = self._drafts.get(self._game_id, self._saved_text)
        if draft:
            self.entries_box.insert("1.0", draft)
        self.entries_box.edit_reset()
        self.entries_box.configure(state="normal" if dictionary is not None else "disabled")
        self.save_button.configure(state="normal" if dictionary is not None else "disabled")
        self.delete_profile_button.configure(
            state="normal" if dictionary is not None and dictionary.is_saved else "disabled",
        )

    def _show_usage(self):
        texts = self.texts
        self.desktop_button.pack_forget()
        if self._game_id is None:
            self.profile_status.configure(text=texts["no_profile"])
            if not self._window_capture and self._desktop_id is not None:
                self.desktop_button.configure(text=texts["clear_desktop"])
                self.desktop_button.pack(side="right")
        elif self._window_capture:
            self.profile_status.configure(
                text=texts["window_active" if self._game_id == self._window_id else "window_inactive"],
            )
        else:
            active = self._game_id == self._desktop_id
            self.profile_status.configure(text=texts["desktop_active" if active else "desktop_inactive"])
            if not active:
                self.desktop_button.configure(text=texts["desktop"])
                self.desktop_button.pack(side="right")

    def _open_create_profile(self):
        self._create_dialog = _CreateDictionaryDialog(
            self, self.texts, self._create_profile, appearance=self._appearance,
        )
        self._create_dialog.show()
        self._create_dialog.name_entry.focus_set()

    def _create_profile(self, name):
        name = name.strip()
        if not name:
            raise ValueError(self.texts["empty_profile"])
        if desktop_game_id(name) in self._catalog:
            raise ValueError(self.texts["duplicate_profile"])
        game_id, label = self._create(name)
        self._catalog[game_id] = label
        self._update_profiles(game_id)

    def _delete_profile(self):
        game_id = self._game_id
        if game_id is None or not self._dictionary.is_saved:
            return
        name = self._catalog[game_id]
        if not messagebox.askyesno(
            self.texts["delete_profile"], self.texts["delete_profile_prompt"].format(name=name), parent=self,
        ):
            return
        try:
            self._delete_profile_data(game_id, self._dictionary)
        except (OSError, ValueError) as error:
            self.show_message(str(error))
            return
        if self._desktop_id == game_id:
            self._desktop_id = None
        self._drafts.pop(game_id, None)
        del self._catalog[game_id]
        self._game_id = None
        self._update_profiles(None)
        self.show_message(self.texts["profile_deleted"].format(name=name), success=True)

    def _use_for_desktop(self):
        try:
            self._select_desktop(self._game_id)
        except (OSError, ValueError) as error:
            self.show_message(str(error))
            return
        self._desktop_id = self._game_id
        # Applying a profile can start a session that owns a different dictionary instance.
        self._choose_profile(self.profile_menu.get())

    def _save(self):
        dictionary = self._dictionary
        if dictionary is None:
            return
        try:
            count = self._write_list(dictionary, self.entries_box.get("1.0", "end-1c"))
        except self._error_type as error:
            self.show_message(self.texts[error.reason].format(line=error.line))
            self.entries_box.mark_set("insert", f"{error.line}.0")
            self.entries_box.see(f"{error.line}.0")
            self.entries_box.focus_set()
            return
        except (OSError, ValueError) as error:
            self.show_message(str(error))
            return
        self._changed(dictionary)
        self._drafts.pop(self._game_id, None)
        self._display_list()
        name = self._catalog[self._game_id]
        self.show_message(self.texts["list_saved"].format(count=count, name=name), success=True)


class GameScriptWindow(GameDictionaryWindow):
    """Shared profile-and-line editor configured for GameScript."""

    def __init__(self, parent, language, catalog, active_id, desktop_id, load, create, select_desktop, changed,
                 *, delete_profile, window_capture=False, appearance=None):
        super().__init__(
            parent, language, catalog, active_id, desktop_id, load, create, select_desktop, changed,
            delete_profile=delete_profile, window_capture=window_capture,
            labels=SCRIPT_LABELS[language],
            read_list=lambda item: item.entries_text(),
            write_list=lambda item, text: item.replace_entries_text(text),
            error_type=ScriptListError,
            appearance=appearance,
        )


class _CreateDictionaryDialog(_DictionaryDialog):
    def __init__(self, parent, texts, create, *, appearance=None):
        super().__init__(parent, texts["new"])
        self.transient(parent)
        self.resizable(False, False)
        self.configure(fg_color="#181825")
        heading = ctk.CTkLabel(self, text=texts["game"], anchor="w")
        heading.pack(fill="x", padx=16, pady=(12, 2))
        self.name_entry = ctk.CTkEntry(self, width=320)
        self.name_entry.pack(fill="x", padx=16)
        self.status.configure(wraplength=320)
        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.pack(side="bottom", fill="x", padx=16, pady=12)

        def submit():
            try:
                create(self.name_entry.get())
            except (OSError, ValueError) as error:
                self.status.configure(text=str(error))
                self.status.pack(fill="x", padx=16)
            else:
                self.destroy()
                parent.entries_box.focus_set()

        self.create_button = ctk.CTkButton(actions, text=texts["new"], command=submit)
        self.create_button.pack(side="right")
        cancel_button = ctk.CTkButton(actions, text=texts["cancel"], command=self.destroy, fg_color="#28384d",
                                      hover_color="#344962", width=80)
        cancel_button.pack(side="right", padx=(0, 8))
        if appearance is not None:
            heading.configure(text_color=appearance.ink)
            self.name_entry.configure(fg_color="#20202e", border_color=appearance.border)
            self.create_button.configure(fg_color=appearance.control, hover_color=appearance.hover, text_color=appearance.ink)
            cancel_button.configure(fg_color=appearance.surface, hover_color=appearance.hover, text_color=appearance.ink)
        self.bind("<Return>", lambda _event: submit())


SPEAKER_BOX_LABELS = {
    "VI": {
        "title": "Ô tên người nói", "mark": "Đánh dấu ô tên", "clear": "Bỏ dấu", "close": "Đóng",
        "marked": "Đã đánh dấu", "unmarked": "Chưa đánh dấu", "empty": "Chọn vùng trên màn hình chính trước.",
        "separate": "Crop này đã có vai trò Tên người nói.",
        "disabled": "Lưu cài đặt với từ điển game bật, OCR văn bản → Qwen và Vision tắt, rồi mở lại.",
    },
    "EN": {
        "title": "Speaker-name boxes", "mark": "Mark name box", "clear": "Clear", "close": "Close",
        "marked": "Marked", "unmarked": "Unmarked", "empty": "Select the region on the dashboard first.",
        "separate": "This crop already has the Speaker role.",
        "disabled": "Save settings with Game dictionary on, text OCR → Qwen, and Vision off, then reopen.",
    },
}


class SpeakerBoxesWindow(_DictionaryDialog):
    def __init__(self, parent, language, rows, pick, clear, *, settings_parent=None, appearance=None):
        self._texts = texts = SPEAKER_BOX_LABELS[language]
        super().__init__(parent, texts["title"])
        self._rows = rows
        self._pick = pick
        self._clear = clear
        self._settings_parent = settings_parent
        self._appearance = appearance
        self.configure(fg_color="#181825")
        self.resizable(False, False)
        self._content = ctk.CTkFrame(self, fg_color="transparent")
        self._content.pack(fill="both", expand=True, padx=16, pady=(12, 0))
        self.close_button = ctk.CTkButton(self, text=texts["close"], command=self.destroy, width=82)
        if appearance is not None:
            self.close_button.configure(fg_color=appearance.control, hover_color=appearance.hover, text_color=appearance.ink)
        self.close_button.pack(anchor="e", padx=16, pady=12)
        self._render_rows()

    def _render_rows(self):
        for widget in self._content.winfo_children():
            widget.destroy()
        texts = self._texts
        appearance = self._appearance
        self.mark_buttons, self.clear_buttons = {}, {}
        rows = self._rows()
        if not rows:
            label = ctk.CTkLabel(self._content, text=texts["disabled"], wraplength=380, justify="left")
            if appearance is not None:
                label.configure(text_color=appearance.ink)
            label.pack(anchor="w")
        for index, crop, markable, unavailable in rows:
            marked = crop is not None and crop.speaker_box is not None
            row = ctk.CTkFrame(self._content, fg_color="transparent")
            row.pack(fill="x", pady=(0, 7))
            crop_label = ctk.CTkLabel(row, text=f"Crop {index + 1}", width=60, anchor="w")
            if appearance is not None:
                crop_label.configure(text_color=appearance.ink)
            crop_label.pack(side="left")
            status = unavailable or ("marked" if marked else "unmarked")
            status_label = ctk.CTkLabel(row, text=texts[status], width=116, wraplength=150, anchor="w", justify="left")
            if appearance is not None:
                status_label.configure(text_color=appearance.ink)
            status_label.pack(side="left", fill="x", expand=True, padx=(0, 8))
            self.mark_buttons[index] = ctk.CTkButton(
                row, text=texts["mark"], width=106, state="normal" if markable else "disabled",
                command=lambda i=index: self._pick(i, speaker=True, on_picker_state=self._on_picker_state),
            )
            if appearance is not None:
                self.mark_buttons[index].configure(
                    fg_color=appearance.control, hover_color=appearance.hover, text_color=appearance.ink,
                )
            self.mark_buttons[index].pack(side="left", padx=(0, 6))
            self.clear_buttons[index] = ctk.CTkButton(
                row, text=texts["clear"], width=66, state="normal" if marked else "disabled",
                fg_color="#613344", hover_color="#783e54", command=lambda i=index, c=crop: self._remove(i, c),
            )
            self.clear_buttons[index].pack(side="left")

    def _remove(self, index, crop):
        self._clear(index, crop)
        self._render_rows()

    def _on_picker_state(self, picking):
        if not self.winfo_exists():
            return
        parent = self._settings_parent
        if picking:
            self.withdraw()
            if parent is not None:
                parent.withdraw()
        else:
            if parent is not None and parent.winfo_exists():
                parent.deiconify()
            self._render_rows()
            self.deiconify()
            self.show()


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
