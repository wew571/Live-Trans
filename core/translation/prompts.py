"""Text prompt composition; deliberately independent of session/cache state."""

import json


TEXT_SYSTEM_PROMPT = """Dịch lời thoại tiếng Nhật hoặc tiếng Anh sang phụ đề tiếng Việt tự nhiên, sát ý.
Đầu vào là tên người nói nếu biết và các dòng văn bản thuộc một lượt thoại. Đọc các dòng như một đoạn liên tục.
Chỉ trả về bản dịch của lời thoại, bỏ nhãn tên người nói. Giữ sắc thái, ngập ngừng và dấu ngoặc độc thoại nếu có.
Không tự thêm chủ ngữ, sự kiện hay lời giải thích khi bản gốc mơ hồ."""


def text_turn(text: str, *, speaker: str = "", role: str = "dialogue", glossary=()) -> str:
    if role == "speaker":
        return f"Vùng tên người nói. Chỉ trả về tên.\nTên:\n{text}"
    current = f"Lời thoại:\n{text}"
    if speaker:
        current = f"Người nói: {speaker}\n{current}"
    if glossary:
        current = (
            "Thuật ngữ bắt buộc (gốc → dịch):\n"
            f"{json.dumps(glossary, ensure_ascii=False)}\n\n{current}"
        )
    return current
