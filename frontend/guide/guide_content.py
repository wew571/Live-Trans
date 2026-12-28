from core.translation.qwen_assets import DEFAULT_QWEN_QUANT, qwen_asset, qwen_quant_options


HARDWARE_ROWS = (
    ("Flash", "Mitsua + VinAI", "8 GB", None),
    ("Medium", "NLLB Custom ONNX / VinAI", "8 GB", None),
    ("High", "Qwen 2B", "16 GB", "~3 GB"),
    ("Ultra", "Qwen 4B", "16 GB", "~5 GB"),
    ("Extreme", "Qwen 9B", "16 GB", "~8 GB"),
    ("Ultimate", "Qwen 27B", "32 GB", "~24 GB"),
    ("Singularity", "Singularity · Live Medium (3.7B)", "16 GB", "~4 GB"),
)


def _quant_sizes(lang):
    sizes = []
    for quant in qwen_quant_options("9b"):
        size = f"{qwen_asset('9b', quant).size / 1_000_000_000:.2f}"
        if lang == "VI":
            size = size.replace(".", ",")
        sizes.append(f"{quant} ~{size} GB")
    return " · ".join(sizes)


GUIDE_TEXT = {
    "VI": {
        "title": "Hướng dẫn Live Trans",
        "subtitle": "Chọn một mục để xem cách sử dụng.",
        "close": "Đóng",
        "hardware_headings": ("Mức", "Mô hình chính", "RAM máy", "VRAM trống"),
        "cpu": "Dùng được CPU",
        "hardware_note": (
            f"Các mốc là ước tính, chưa benchmark trên từng cấu hình. Mốc VRAM áp dụng khi "
            f"chạy Qwen chủ yếu trên GPU hỗ trợ Vulkan, với {DEFAULT_QWEN_QUANT}, context "
            "3.000 token và Vision tắt. Tính theo VRAM còn trống khi game đang chạy. "
            "Vision và context lớn có thể cần thêm bộ nhớ."
        ),
        "chapters": (
            ("Bắt đầu nhanh", (
                ("1. Chuẩn bị Flash", "Ở lần mở đầu, bấm Cài nhanh Flash. Khi báo sẵn sàng, bấm Tiếp tục."),
                ("2. Chọn vùng chữ", "Chọn Dịch vùng màn hình, bấm Chọn vùng rồi khoanh quanh lời thoại hoặc phụ đề."),
                ("3. Bắt đầu dịch", "Bấm Bắt đầu rồi quay lại ứng dụng hoặc game để xem phụ đề. Nhấn phím ` để bắt đầu hoặc dừng dịch. Dùng Xóa đè để dọn phụ đề đang hiện."),
            )),
            ("Các chế độ dịch", (
                ("Dịch vùng màn hình", "Khoanh quanh phần chữ bằng Chọn vùng. Dùng Toàn màn hình để quét màn hình chính."),
                ("Dịch cửa sổ để quay", "Bấm Chọn cửa sổ để chọn ứng dụng. Khoanh riêng hộp thoại hoặc dùng Toàn cửa sổ. Bắt đầu dịch rồi chuyển về cửa sổ đó để xem phụ đề."),
                ("Dịch một lần", "Dùng cho một cảnh tĩnh, như menu hoặc ảnh. Chọn vùng rồi bấm Bắt đầu để chụp và dịch một lần. Bấm lại để chụp cảnh mới."),
                ("Text Hook", "Đọc lời thoại trực tiếp từ tiến trình game mà không cần OCR. Xem chi tiết từng bước và danh sách engine hỗ trợ trong mục Text Hook bên dưới."),
            )),
            ("Text Hook", (
                ("1. Bật và chọn luồng chữ", "Mở game ở chế độ cửa sổ hoặc cửa sổ không viền. Gạt Text Hook trên màn hình chính, bấm Chọn cửa sổ game hoặc Chọn game (.exe) rồi bấm Bắt đầu. Chuyển qua 1–2 câu thoại, xem trước trong Chọn luồng chữ và bấm Dịch luồng này khi nội dung khớp với game. App tự ghi nhớ lựa chọn cho lần chơi sau."),
                ("2. Engine hỗ trợ & Bảo vệ Anti-Cheat", "Tích hợp bộ Text Hook Frida cho game Windows x86/x64, hỗ trợ Ren'Py, Kirikiri, Artemis, RPG Maker RGSS, Unity, Unreal Engine, Godot, NW.js / Electron, .NET và game dùng Win32 GDI kèm chế độ tự dò luồng chữ. Trước khi kết nối, app tự kiểm tra và chặn gắn vào tiến trình nếu phát hiện phần mềm Anti-Cheat."),
                ("3. Đa luồng & Luồng tên người nói", "Khi game tách riêng lời thoại chính và khung lựa chọn, bật Đa luồng Text Hook trong Cài đặt → Nâng cao để dịch song song 2 luồng. Nếu tên nhân vật nằm ở luồng riêng, chọn mục Luồng tên người nói để Qwen giữ đúng ngữ cảnh hội thoại."),
                ("4. Định vị phụ đề & Yêu cầu", "App dùng PP-OCRv6 Tiny Det để đặt phụ đề đúng hộp thoại (có thể bấm Dò vị trí bằng OCR nếu cần; khi thiếu tọa độ, phụ đề hiện gọn gần đáy cửa sổ). Cần có thư viện frida (cài trong Quản lý mô hình → Thư viện) và Microsoft Visual C++ v14 Redistributable (x64). Nếu game không có luồng phù hợp, tắt Text Hook để dùng OCR."),
            )),
            ("Mức dịch và quản lý mô hình", (
                ("Flash", "Dùng để bắt đầu và ưu tiên tốc độ."),
                ("Medium", "Dùng bộ dò chữ Medium và dịch Nhật → Việt trực tiếp. Mô hình Nhật → Việt của mức này dành cho mục đích nghiên cứu."),
                ("High, Ultra, Extreme, Ultimate", "Dùng Qwen. Mức cao hơn dùng mô hình lớn hơn và có thể cần thêm bộ nhớ."),
                ("Singularity · Live Medium", "Mô hình 3,74B chưng cất chuyên biệt cho dịch Nhật/Anh → Việt với bộ từ vựng rút gọn 65.536 token (nhẹ VRAM hơn Ultra, không dùng Vision/Thinking). Hỗ trợ lượng tử IQ4_XS đến Q8_0 và bộ tăng tốc Live EAGLE 3 v4 / v5 riêng."),
                ("Tải và đổi mức", "Mở Cài đặt, chọn mức rồi bấm Lưu. Nếu báo thiếu, mở Quản lý mô hình rồi kiểm tra Mô hình, Bộ chạy và Thư viện theo thông báo. Tải xong, quay lại Cài đặt để chọn và lưu mức. Cấu hình áp dụng ở lần Bắt đầu tiếp theo."),
            )),
            ("Cấu hình tham khảo", None),
            ("Lượng tử Qwen", (
                (f"Mặc định · {DEFAULT_QWEN_QUANT}", "Bắt đầu với bản mặc định để cân bằng dung lượng và độ chính xác. Đổi lượng tử sẽ đổi cách lưu trọng số của cùng mô hình, ví dụ Qwen 9B vẫn là 9B."),
                ("-- Nhẹ hơn · IQ4_NL, IQ4_XS", "Thử khi thiếu một ít bộ nhớ. So lại vài câu thoại quen thuộc sau khi đổi. Danh sách lựa chọn tùy theo mức Qwen."),
                ("-- Nhẹ nhất · IQ3_XS", "Giảm thêm dung lượng, bản dịch có thể kém ổn định hơn. Có ở High, Ultra và Extreme."),
                ("-- Nặng hơn · Q6_K, Q8_0", "Giữ trọng số gần bản gốc hơn và cần thêm bộ nhớ. Nếu còn dư bộ nhớ, thử Q6_K trước rồi so trên cùng đoạn thoại. Q8_0 là bản lớn nhất trong danh sách."),
                ("Ví dụ dung lượng tải của Extreme (9B)", _quant_sizes("VI") + ". Khi chạy cần thêm bộ nhớ cho ngữ cảnh và xử lý."),
            )),
            ("Độ sáng tạo (Temperature)", (
                ("Temperature là gì?", "Thanh kéo Độ sáng tạo (Temperature) nằm trong Cài đặt → Nâng cao từ mức High trở lên (0.0 đến 1.5, bước 0.1). Thông số này chỉnh độ linh hoạt khi Qwen chọn từ dịch lời thoại: số càng thấp câu chữ càng cố định, số càng cao cách diễn đạt càng đa dạng. Riêng vùng tên người nói luôn tự giữ cố định ở 0.0 để tên nhân vật không bị nhảy cách viết giữa các câu."),
                ("Mặc định · 0.0 (Khuyên dùng khi mới bắt đầu)", "Mô hình luôn chọn cách dịch ổn định và bám sát câu gốc nhất. Cùng một câu dịch lại sẽ cho kết quả nhất quán, hạn chế tối đa việc tự suy diễn ở các mô hình nhỏ như High (2B) hoặc Ultra (4B). Nếu bạn chưa quen với mô hình ngôn ngữ, hãy giữ nguyên 0.0."),
                ("Hội thoại tự nhiên hơn · 0.2 – 0.5", "Giúp lời thoại đời thường trong game hoặc manga mềm mại, bớt khô cứng hơn mà vẫn giữ đúng ý gốc. Khoảng này phát huy tốt nhất từ mức Ultra (4B), Extreme (9B) đến Ultimate (27B)."),
                ("Khi bật Thinking · 0.6", "Khi tích chọn Thinking để mô hình suy luận trước khi dịch, mức 0.5 – 0.6 giúp bước suy nghĩ mượt mà hơn, tránh lặp ý và cho câu trả lời cuối tự nhiên."),
                ("Thử nghiệm sáng tạo · 0.8 – 1.5", "Cách dùng từ phóng khoáng và giàu biến hóa, nhưng dễ dịch thoáng quá mức, lệch giọng nhân vật hoặc thêm ý không có trong bản gốc (nhất là ở mức 2B và 4B). Nếu thấy bản dịch kém ổn định, hãy kéo thanh trượt về lại 0.0 – 0.3."),
            )),
            ("Tăng tốc giải mã", (
                ("Tăng tốc giải mã là gì?", "Tùy chọn Tăng tốc giải mã dùng một mô hình nháp nhỏ đoán trước nhiều token để mô hình chính xác nhận cùng lúc, giúp tăng tốc độ sinh chữ (t/s) và giảm độ trễ mà không làm giảm chất lượng dịch. Do khác bộ từ vựng, các mức từ Ultimate trở xuống chỉ dùng từ Live EAGLE 3 v3 trở xuống (nhóm Tăng tốc Qwen), còn Singularity chỉ dùng Live EAGLE 3 v4 / v5 (nhóm Tăng tốc Singularity)."),
                ("Mặc định · Không", "Chạy mô hình chính trực tiếp, không dùng thêm VRAM cho mô hình nháp. Phù hợp khi GPU còn ít bộ nhớ trống hoặc khi bạn bật Vision / Thinking."),
                ("Singularity · Live EAGLE 3 v5 (Khuyên dùng cho Q4_K_M / IQ4_XS)", "Mô hình nháp huấn luyện khớp lượng tử riêng cho Singularity · Live Medium bản Q4_K_M (~127 MB) và IQ4_XS (~117 MB). Tự động khớp đúng bản lượng tử với mô hình chính để đạt tốc độ cao nhất trên Vulkan/CUDA."),
                ("Singularity · Live EAGLE 3 v4 (Đủ 5 mức lượng tử)", "Mô hình nháp dùng chung cho toàn bộ 5 bản lượng tử của Singularity · Live Medium (IQ4_XS, Q4_K_M, Q5_K_M, Q6_K, Q8_0). Với Q5_K_M, Q6_K và Q8_0, app tự động chỉ mở v4 đúng lượng tử tương ứng."),
                ("Ultra (Qwen 4B) · Live EAGLE 3 v3 (Khuyên dùng)", "Mô hình nháp compact thế hệ mới cho dịch Nhật/Anh → Việt trên Qwen3.5-4B (~129 MiB, vocab nháp 24.576 token, chạy gọn trên GPU 6 GB VRAM). Bản Q4_K_M đo nhanh hơn v2 khoảng 4–6% trên cấu hình tham khảo RTX 3050 6 GB Vulkan."),
                ("Ultra (Qwen 4B) · Live EAGLE 3 v2 & v1", "v2 (~178 MiB) là lựa chọn dự phòng tốt cho UD-Q5_K_XL; v1 (~138 MiB) là phiên bản nháp ban đầu để so sánh tốc độ hoặc giữ cấu hình cũ."),
                ("Ultra (Qwen 4B) · DFlash", "Mô hình nháp dung lượng lớn hơn (~433 MiB tải về, tốn thêm ~2,2 GiB VRAM, cần GPU từ 8 GB VRAM trở lên). Nghiêng về tiếng Anh/Code hơn là dịch tiếng Việt; với game Nhật/Anh → Việt, Live EAGLE 3 thường nhẹ VRAM hơn."),
                ("Cách tải và theo dõi tốc độ", "Các gói tăng tốc đều không bắt buộc — tải tại Quản lý mô hình → Bộ chạy → Tăng tốc Qwen (v1–v3, DFlash) hoặc Tăng tốc Singularity (v4–v5), rồi chọn trong Cài đặt và bấm Lưu. Xem tốc độ (t/s) và độ trễ (ms/s) trực tiếp trên thẻ Hệ thống hoặc thanh Overlay."),
            )),
            ("Tùy chỉnh nâng cao", (
                ("Nhiều vùng và ngữ cảnh", "Chọn từ một đến ba vùng trong Cài đặt rồi khoanh theo thứ tự trên màn hình chính. Dùng khung xem trước để kiểm tra. Khi sang đoạn hội thoại mới, bấm Xóa ngữ cảnh để bỏ các lượt thoại trước."),
                ("OCR và luồng dịch", "Trong Cài đặt Live Trans → Nâng cao, Det tìm vùng chữ và Rec đọc chữ trong vùng. Chọn Tiny, Small hoặc Medium riêng cho từng bước. Cài nhanh Flash cài Tiny Det để Text Hook tìm vị trí đặt phụ đề. Tiny Rec có trong nhóm OCR bổ sung và thiếu hiragana, katakana. Với chữ Nhật, hãy dùng Small Rec hoặc Medium Rec, ví dụ Tiny Det + Small Rec."),
                ("Quy tắc Qwen", "Mở Quản lý quy tắc, lưu một bộ quy tắc có tên, chọn bộ đó rồi bấm Lưu trong Cài đặt. Với nhiều vùng, có thể dùng vai trò Tên người nói cho vùng tên. Để xóa, chọn slot rồi bấm Xóa quy tắc."),
                ("Vision và Thinking", "Vision cho Qwen đọc ảnh, khả dụng từ High. Cài llama.cpp Vulkan (Qwen), tệp mmproj đúng mức và PP-OCRv6 Tiny Det để tách vùng chữ (cùng PP-OCRv6 Small Rec nếu bật Kịch bản để đối chiếu kịch bản trước khi gọi Vision). Khi bật Vision, Từ điển game sẽ tự ẩn. Khi tắt Vision, từ High trở lên app nạp Det và Rec đã chọn trong lúc Qwen khởi động. Thinking cho phép mô hình suy luận trước khi đưa câu trả lời cuối."),
                ("Giao diện Cài đặt", "Tối giản mở trực tiếp trong app. Nâng cao dùng WebView2 và có tùy chọn Animation. Sau khi lưu, mở lại Cài đặt để xem giao diện đã chọn."),
            )),
            ("Từ điển game", (
                ("1. Mở từ điển game", "Chọn Dịch vùng màn hình hoặc chọn cửa sổ game trước. Tắt Text Hook. Dùng OCR văn bản với Qwen, ví dụ mức High, và tắt Vision. Vào Cài đặt → Nâng cao, gạt Bật từ điển game rồi bấm Từ điển game."),
                ("2. Chọn từ điển cho game", "Nếu dịch vùng màn hình, bấm Tạo từ điển và đặt tên game, hoặc chọn từ điển đã có. Bấm Dùng từ điển này nếu chưa thấy trạng thái Đang dùng cho vùng màn hình. Nếu dịch theo cửa sổ, chọn mục ghi tên cửa sổ game."),
                ("3. Dán danh sách tên rồi lưu", "Trong ô Tên và biệt danh, nhập tên gốc bên trái dấu = và tên muốn hiển thị bên phải. Mỗi tên hoặc biệt danh nằm trên một dòng.\nカレンブーケドール = Curren Bouquetd'or\nブーケ = Bouquet\nBấm Lưu từ điển. Nếu có lỗi, app báo số dòng cần sửa. Sau đó đóng cửa sổ Từ điển game và bấm Lưu trong Cài đặt để bật tính năng khi dịch."),
                ("4. Chọn vùng rồi bắt đầu dịch", "Trên màn hình chính, bấm Chọn vùng, khoanh hộp thoại và bấm Bắt đầu. App tự tra từ điển sau khi đọc chữ. Dòng chỉ có tên khớp từ điển sẽ hiện cách viết đã lưu. Khi tên nằm trong câu, Qwen nhận câu gốc và cách viết đã lưu để dịch cả câu."),
                ("Lịch sử hội thoại", "Qwen chỉ dùng các lượt trước khi Lượt thoại trong ngữ cảnh lớn hơn 0. Đặt về 0 để dịch từng câu mà vẫn dùng từ điển."),
                ("Tùy chọn đánh dấu ô tên người nói", "Nếu muốn chỉ rõ ai đang nói, chọn vùng dịch trước. Vào Cài đặt → Nâng cao → Ô tên người nói, bấm Đánh dấu ô tên cạnh crop cần chỉnh rồi khoanh ô tên. Có thể bấm Bỏ dấu để xóa ô tên của crop đó. Nếu tên ở một vùng riêng, có thể gán quy tắc có dòng đầu là Vai trò: Tên người nói."),
                ("Sửa hoặc xóa tên đã lưu", "Đổi phần bên phải dấu =, hoặc xóa cả dòng để bỏ một tên, rồi bấm Lưu từ điển. Nút Xóa từ điển xóa toàn bộ từ điển đang chọn sau khi xác nhận."),
            )),
            ("Kịch bản", (
                ("1. Bật và mở kịch bản", "Vào Cài đặt → Nâng cao, gạt Bật kịch bản (tự tắt Từ điển game) rồi bấm Kịch bản. Kịch bản dùng được với mọi mức từ Flash đến Singularity, gồm OCR, Qwen Vision và Text Hook."),
                ("2. Chọn kịch bản cho game", "Với chế độ Cửa sổ hoặc Text Hook, chọn mục mang tên game đang chọn. Với Dịch vùng màn hình, bấm Tạo kịch bản, đặt tên rồi bấm Dùng kịch bản này."),
                ("3. Nhập câu thoại rồi lưu", "Mỗi dòng nhập câu gốc bên trái dấu = và câu dịch mong muốn bên phải. Dùng \\n nếu muốn xuống dòng phụ đề.\nおはよう = Chào buổi sáng\nBấm Lưu kịch bản rồi bấm Lưu trong Cài đặt để áp dụng."),
                ("4. Cách hoạt động khi dịch", "Khi gặp câu trùng với kịch bản, app hiện ngay câu đã lưu mà không cần gọi mô hình dịch. Câu chưa có trong kịch bản vẫn được dịch bình thường."),
            )),
            ("Lỗi thường gặp", (
                ("Chưa thấy phụ đề", "Xem trạng thái trên màn hình chính. Nếu đang nạp mô hình, đợi phiên bắt đầu. Kiểm tra vùng chọn có chữ và đưa cửa sổ nguồn ra trước nếu đang dịch theo cửa sổ."),
                ("OCR đọc sai", "Thử khoanh sát dòng chữ rồi kiểm tra lại bằng khung xem trước."),
                ("Text Hook chưa có luồng chữ", "Kiểm tra game đang chạy, chuyển qua vài câu thoại rồi xem lại danh sách. Nếu chưa tìm được luồng phù hợp, tắt Text Hook để dùng OCR. Khi báo thiếu Visual C++, tìm mục cài đặt trong Quản lý mô hình → Thư viện → Windows."),
                ("Thiếu mô hình, bộ chạy hoặc thư viện", "Tìm tên mục app báo thiếu trong Quản lý mô hình, tải hoặc cài, kiểm tra lại trạng thái rồi bắt đầu phiên mới."),
            )),
        ),
    },
    "EN": {
        "title": "Live Trans Guide",
        "subtitle": "Select a section to see how it works.",
        "close": "Close",
        "hardware_headings": ("Preset", "Main model", "System RAM", "Free VRAM"),
        "cpu": "CPU supported",
        "hardware_note": (
            f"These estimates have yet to be benchmarked across configurations. Free VRAM estimates "
            f"assume Qwen runs mostly on a Vulkan GPU, with {DEFAULT_QWEN_QUANT}, a 3,000-token "
            "context, and Vision off. Check free VRAM while your game is running. Vision and "
            "longer contexts can require more memory."
        ),
        "chapters": (
            ("Quick start", (
                ("1. Set up Flash", "On first launch, click Quick Flash Setup. Once Flash is ready, click Continue."),
                ("2. Select the text area", "Choose Translate screen area, click Select Area, and draw around the dialogue or subtitles."),
                ("3. Start translating", "Click Start and return to the app or game to see subtitles. Press ` to start or stop. Use Clear overlay to remove the current subtitles."),
            )),
            ("Translation modes", (
                ("Translate screen area", "Use Select Area to draw around the text. Choose Full screen to scan the main display."),
                ("Translate window for recording", "Click Choose window and select an app. Select a small area or use Whole window. Click Start and switch back to the source window."),
                ("Translate once", "Use this for a still scene, such as a menu or an image. Select an area, then click Start to capture and translate once. Click again to capture a new scene."),
                ("Text Hook", "Read game dialogue directly from the game process without OCR. See the dedicated Text Hook chapter below for step-by-step setup and supported engines."),
            )),
            ("Text Hook", (
                ("1. Connect and pick a stream", "Run the game in windowed or borderless mode. Turn on Text Hook on the dashboard, select the game window or .exe file, and click Start. Advance through 1–2 lines, preview the text in Choose text stream, and click Translate stream when it matches the dialogue. Live Trans remembers your choice next time."),
                ("2. Supported engines & Anti-Cheat safety", "Uses the integrated Frida Text Hook for x86/x64 Windows games, supporting Ren'Py, Kirikiri, Artemis, RPG Maker RGSS, Unity, Unreal Engine, Godot, NW.js / Electron, .NET, and Win32 GDI with automatic stream discovery. Before touching a process, it automatically blocks attachment if Anti-Cheat software is detected."),
                ("3. Dual streams & speaker stream", "When a game splits dialogue and choices across separate streams, enable Dual Text Hook streams under Settings → Advanced to translate two streams in parallel. If character names arrive on a separate stream, select it in the Speaker stream picker so Qwen keeps accurate context."),
                ("4. Subtitle placement & requirements", "Uses PP-OCRv6 Tiny Det to align subtitles with the dialogue box (use OCR layout discovery if needed; otherwise subtitles appear cleanly near the bottom). Requires the frida library (Model Manager → Libraries) and Microsoft Visual C++ v14 Redistributable (x64). If no stream matches, turn off Text Hook to fall back to OCR."),
            )),
            ("Presets and Model Manager", (
                ("Flash", "Start here when speed matters."),
                ("Medium", "Uses the Medium text detector and translates Japanese directly into Vietnamese. Its Japanese-to-Vietnamese model is for research use."),
                ("High, Ultra, Extreme, Ultimate", "Use Qwen. Higher presets use larger models and can require more memory."),
                ("Singularity · Live Medium", "Specialized 3.74B distilled Japanese/English → Vietnamese translator with a pruned 65,536-token vocabulary (lighter VRAM than Ultra; text-only without Vision or Thinking). Supports IQ4_XS through Q8_0 plus dedicated Live EAGLE 3 v4 / v5 draft models."),
                ("Install and switch presets", "Open Settings, select a preset, and click Save. If anything is missing, look under Models, Runtimes, or Libraries in Model Manager. After installing the missing items, select and save the preset in Settings. It takes effect the next time you click Start."),
            )),
            ("Hardware estimates", None),
            ("Qwen quantization", (
                (f"Default · {DEFAULT_QWEN_QUANT}", "Start with the default for a balance of size and fidelity. Quantization changes how the model weights are stored. Qwen 9B stays a 9B model."),
                ("Smaller · IQ4_NL, IQ4_XS", "Try one if you are a little short on memory. Compare a few familiar lines afterward. Available options depend on the preset."),
                ("Smallest · IQ3_XS", "Saves more memory, with potentially less consistent translations. Available for High, Ultra, and Extreme."),
                ("Larger · Q6_K, Q8_0", "Preserve more weight precision and need more memory. If you have room, try Q6_K first and compare the same dialogue. Q8_0 is the largest option."),
                ("Example download sizes for Extreme (9B)", _quant_sizes("EN") + ". The running model also needs memory for context and processing."),
            )),
            ("Temperature (Qwen)", (
                ("What is Temperature?", "The Temperature slider appears under Settings → Advanced from High and higher presets (0.0 to 1.5, step 0.1). It controls how strictly or flexibly Qwen chooses words when translating dialogue: lower values keep phrasing predictable, while higher values allow more variety. Speaker-name regions always stay pinned at 0.0 so character names remain consistent across turns."),
                ("Default · 0.0 (Recommended to start)", "Always picks the most stable, literal-faithful phrasing. Translating the same line twice gives consistent results and minimizes drift on compact models like High (2B) and Ultra (4B). If you are new to language models, keep it at 0.0."),
                ("More natural dialogue · 0.2 – 0.5", "Softens stiff phrasing in everyday game or manga conversations while staying faithful to the original meaning. Works best on Ultra (4B), Extreme (9B), and Ultimate (27B)."),
                ("With Thinking on · 0.6", "When Thinking is enabled so the model reasons before answering, setting Temperature around 0.5 – 0.6 helps avoid repetitive reasoning loops and produces smoother final lines."),
                ("Creative / experimental · 0.8 – 1.5", "Produces looser, more varied phrasing, with a higher chance of paraphrasing too freely or adding unstated nuance (especially on 2B and 4B models). If translations feel inconsistent, slide back down to 0.0 – 0.3."),
            )),
            ("Speculative decoding", (
                ("What is speculative decoding?", "Speculative decoding pairs the main translator with a compact draft model that predicts multiple tokens ahead for parallel verification, increasing token speed (t/s) and lowering latency without reducing quality. Because of vocabulary differences, presets up to Ultimate only use Live EAGLE 3 v3 and earlier (Qwen Acceleration), while Singularity only uses Live EAGLE 3 v4 / v5 (Singularity Acceleration)."),
                ("Default · None", "Runs the main model directly without extra draft VRAM. Best when GPU memory is tight or when Vision / Thinking is enabled."),
                ("Singularity · Live EAGLE 3 v5 (Recommended for Q4_K_M / IQ4_XS)", "Quant-aware draft model tuned specifically for Singularity · Live Medium Q4_K_M (~127 MB) and IQ4_XS (~117 MB). Automatically matches the selected model quantization for peak speed on Vulkan and CUDA."),
                ("Singularity · Live EAGLE 3 v4 (All 5 quantizations)", "Universal draft model covering all 5 quantizations of Singularity · Live Medium (IQ4_XS, Q4_K_M, Q5_K_M, Q6_K, Q8_0). For Q5_K_M, Q6_K, and Q8_0, Settings automatically limits choices to the matching v4 quant."),
                ("Ultra (Qwen 4B) · Live EAGLE 3 v3 (Recommended)", "Compact next-generation draft model trained for Japanese/English → Vietnamese translation on Qwen3.5-4B (~129 MiB, 24,576-token draft vocab, fits cleanly on 6 GB VRAM GPUs). In the RTX 3050 6 GB Vulkan reference benchmark, the Q4_K_M build was about 4–6% faster than v2."),
                ("Ultra (Qwen 4B) · Live EAGLE 3 v2 & v1", "v2 (~178 MiB) remains a solid fallback for UD-Q5_K_XL; v1 (~138 MiB) is the original draft model for speed comparisons or older setups."),
                ("Ultra (Qwen 4B) · DFlash", "Larger general-purpose draft model (~433 MiB download, +2.2 GiB VRAM, requires an 8 GB+ GPU). Geared more toward English/Code than Vietnamese translation; for game dialogue, Live EAGLE 3 is typically much lighter on VRAM."),
                ("How to install & monitor speed", "All accelerators are optional — download them under Model Manager → Runtimes → Qwen Acceleration (v1–v3, DFlash) or Singularity Acceleration (v4–v5), then select one in Settings and click Save. Track live speed (t/s) and latency (ms/s) in the System card or floating Overlay."),
            )),
            ("Advanced settings", (
                ("Multiple regions and dialogue context", "Choose one to three regions in Settings, then draw them in order on the dashboard. Check the region preview. Use Clear context when a new conversation starts."),
                ("OCR and translation flow", "In Live Trans settings → Advanced, Det finds text regions and Rec reads the text. Pick Tiny, Small, or Medium for each step. Quick Flash Setup installs Tiny Det to position Text Hook subtitles. Tiny Rec is available in the additional OCR group and lacks hiragana and katakana. For Japanese, choose Small Rec or Medium Rec, for example Tiny Det + Small Rec."),
                ("Qwen rules", "Open Manage rules, save a named rule set, select it, and click Save in Settings. With multiple regions, you can assign the speaker-name role to the region containing the name. To remove a rule, select it and click Delete rule."),
                ("Vision and Thinking", "Vision lets Qwen read images and is available from High. Install llama.cpp Vulkan (Qwen), the matching mmproj file, and PP-OCRv6 Tiny Det to locate text regions (plus PP-OCRv6 Small Rec when Script is enabled to match script lines before calling Vision). Game dictionary is hidden while Vision is on. With Vision off, High and higher presets load the selected Det and Rec while Qwen starts. Thinking lets the model reason before returning its final answer."),
                ("Settings interface", "Minimal opens in the app. Advanced uses WebView2 and offers an Animation toggle. Save and reopen Settings to apply this choice."),
            )),
            ("Game dictionary", (
                ("1. Open the game dictionary", "Choose Translate screen area or select the game window first. Turn off Text Hook. Use text OCR with Qwen, such as the High preset, and turn off Vision. In Settings → Advanced, turn on Enable game dictionary and click Game dictionary."),
                ("2. Choose the dictionary for this game", "For screen capture, click Create dictionary and name it after the game, or choose an existing dictionary. Click Use this dictionary if its status is not In use for screen capture. For window capture, select the entry named after the game window."),
                ("3. Paste your names and save", "In Names and nicknames, put the original name on the left of = and the preferred spelling on the right. Put each name or nickname on a separate line.\nカレンブーケドール = Curren Bouquetd'or\nブーケ = Bouquet\nClick Save dictionary. If there's an error, the app shows which line to fix. Close Game dictionary and click Save in Settings to enable it for translation."),
                ("4. Select an area and start translating", "On the dashboard, click Select Area, draw around the dialogue box, and click Start. The app looks up names after OCR. A line containing only a saved name uses its preferred spelling directly. For names inside sentences, Qwen receives the original sentence and the saved spelling."),
                ("Dialogue history", "Qwen receives earlier turns only when Dialogue turns in context is above 0. Set it to 0 to translate each line with the dictionary and without earlier turns."),
                ("Optional speaker-name boxes", "To mark who is speaking, select the translation region first. Open Settings → Advanced → Speaker-name boxes, click Mark name box beside the crop, and draw around the name. Click Clear to remove that crop's name box. For a separate name region, assign a rule starting with Role: Speaker."),
                ("Edit or remove saved names", "Change the spelling on the right of =, or delete the whole line to remove a name. Click Save dictionary when you finish. Delete dictionary removes the entire selected dictionary after confirmation."),
            )),
            ("Script", (
                ("1. Enable and open Script", "Open Settings → Advanced, turn on Enable script (turns off Game dictionary automatically), and click Script. Script works across all presets from Flash to Singularity, including OCR, Qwen Vision, and Text Hook."),
                ("2. Choose a script for the game", "For Window or Text Hook mode, select the entry named after the selected game. For Translate screen area, click Create script, enter a name, and click Use this script."),
                ("3. Enter lines and save", "On each line, put the original line on the left of = and the desired translation on the right. Use \\n to insert a subtitle line break.\nおはよう = Good morning\nClick Save script, then click Save in Settings to apply."),
                ("4. How it works during translation", "When a line matches the script, the app displays the saved translation immediately without calling a translation model. Lines not in the script are still translated normally."),
            )),
            ("Common issues", (
                ("No subtitles yet", "Check the dashboard status. If a model is loading, wait for the session to start. Check that the selected area contains text, and bring the source window forward in window capture mode."),
                ("OCR reads the wrong text", "Try a tighter region around the line and check the preview."),
                ("Text Hook has no usable stream", "Check that the game is running and advance through a few lines. If no stream matches, turn off Text Hook to use OCR. If Visual C++ is missing, look under Model Manager → Libraries → Windows."),
                ("Missing model, runtime, or library", "Find the item named in the message in Model Manager, download or install it, check its status, and start a new session."),
            )),
        ),
    },
}
