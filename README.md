# Live Trans

Live Trans là ứng dụng Windows nhận dạng chữ tiếng Nhật hoặc tiếng Anh trên màn hình và hiển thị bản dịch tiếng Việt ngay tại vị trí chữ gốc. Bạn có thể dùng khi đọc manga, chơi game hoặc xem nội dung có phụ đề.

![Giao diện chính của Live Trans](images/main-ui.png)

## Tính năng

- **Dịch màn hình** — quét màn hình chính hoặc giới hạn trong một đến ba vùng bạn chọn.
- **Dịch cửa sổ** — chọn một cửa sổ cụ thể (hỗ trợ chụp màn hình và quay video bằng NVIDIA App / OBS) và có thể khoanh riêng phần hội thoại hoặc phụ đề bên trong.
- **Text Hook (Frida)** — đọc trực tiếp lời thoại từ game Windows x86/x64 hỗ trợ nhiều engine phổ biến mà không cần OCR.
- **Phụ đề phủ trên màn hình** — xem bản dịch tại vị trí chữ gốc và đối chiếu với văn bản đã nhận dạng trong cửa sổ ứng dụng.
- **Theo dõi hệ thống & HUD Overlay** — xem trực tiếp **CPU, GPU, VRAM, RAM, tốc độ (`t/s`)** và **độ trễ (`ms` / `s`)** trên thanh bên hoặc thanh HUD nổi gọn trên game (tự ghép 2 tầng cùng thanh shortcut khi thu nhỏ app).
- **Xử lý trên máy** — ảnh chụp và văn bản được xử lý bằng mô hình cục bộ, gồm mô hình chuyên biệt **Singularity · Live Medium**, hỗ trợ tăng tốc giải mã (**DFlash**, **Live EAGLE 3 v1–v5**) và bộ chạy **CUDA 12** tùy chọn cho GPU NVIDIA. Sau khi cài đủ thư viện và mô hình, bạn có thể dịch ngoại tuyến.

## Cài đặt và chạy trên Windows

### Cài bằng bộ cài Windows

1. Tải `Live-Trans-Setup-…-win-x64.exe` từ [GitHub Releases](https://github.com/wew571/Live-Trans/releases) và chạy bộ cài.
2. Chọn thư mục cài, ví dụ `D:\Apps\Live Trans`. Khi nâng cấp, giữ thư mục cài trước để dùng lại model và cấu hình đã lưu.
3. Nếu muốn có lối tắt ngoài Desktop, chọn **Create a desktop shortcut** trong bước **Select Additional Tasks**.
4. Mở **Live Trans** từ Start Menu hoặc từ shortcut ngoài Desktop. Bộ cài đã có Python 3.12 riêng cho ứng dụng.
5. Bấm **Cài nhanh Flash** khi mở lần đầu. Bước này cần Internet để tải thư viện và mô hình. Sau khi tải xong, Flash có thể dịch ngoại tuyến.

Để gỡ ứng dụng, chọn **Uninstall Live Trans** trong Start Menu hoặc gỡ **Live Trans** trong mục **Ứng dụng** của Windows.

Nếu Windows chưa có **Microsoft Visual C++ v14 Redistributable (x64)**, hãy cài từ [Microsoft](https://aka.ms/vc14/vc_redist.x64.exe) để chạy ONNX Runtime. Đây là thư viện hệ thống mà OCR Flash sử dụng.

### Chạy từ mã nguồn

#### 1. Cài Python

- Dùng **Windows 10 phiên bản 2004 trở lên hoặc Windows 11**, trên máy x64.
- Cài **Python 3.12 bản 64-bit**. Nếu dùng bộ cài Python 3.12.10, chọn **Windows installer (64-bit)** và giữ các thành phần mặc định gồm `pip`, Tcl/Tk và Python Launcher. [Tải Python 3.12.10](https://www.python.org/downloads/release/python-31210/)
- Chuẩn bị kết nối Internet và dung lượng trống để tải thư viện và mô hình trong lần thiết lập đầu. Ứng dụng có thể chạy trên CPU.

#### 2. Tải mã nguồn

**Cách 1 — Tải ZIP**

1. Trên trang GitHub của dự án, bấm **Code → Download ZIP**.
2. Giải nén ZIP và mở thư mục chứa tệp `main.py`.
3. Trong File Explorer, bấm vào thanh địa chỉ của thư mục, gõ `powershell` rồi nhấn Enter để mở PowerShell ngay tại đó.

**Cách 2 — Dùng Git**

Cài [Git cho Windows](https://git-scm.com/install/windows) nếu máy chưa có Git. Mở PowerShell tại thư mục bạn muốn lưu dự án và chạy:

```powershell
git clone https://github.com/wew571/Live-Trans.git
cd Live-Trans
```

#### 3. Mở ứng dụng và hoàn tất thiết lập

Chạy lần lượt các lệnh dưới đây. Lệnh đầu cần in ra `Python 3.12.x`.

```powershell
py -3.12 --version
py -3.12 main.py
```

Setup tự tải các gói CTranslate2 từ [wew571/elan-mt-bt-ja-en](https://huggingface.co/wew571/elan-mt-bt-ja-en), [wew571/vinai-translate-en2vi-v2](https://huggingface.co/wew571/vinai-translate-en2vi-v2) và, khi chọn NLLB, [wew571/nllb-200-distilled-600M](https://huggingface.co/wew571/nllb-200-distilled-600M) theo commit đã ghim, rồi kiểm tra checksum của từng tệp. Để cài offline, đặt các thư mục `mitsua-ja-en`, `vinai-en-vi` và `nllb-ja-en` vào `models/live-ct2-assets/`. Để dùng nguồn HTTPS khác, đặt `MANGALENS_CT2_BUNDLE_URL` sao cho các thư mục đó nằm trực tiếp dưới URL. Để tạo lại bundle từ trọng số gốc, dùng một môi trường Python riêng cho công cụ chuyển đổi:

```powershell
$ct2BuildEnv = Join-Path $env:TEMP "mangalens-ct2-build"
py -3.12 -m venv $ct2BuildEnv
& "$ct2BuildEnv/Scripts/python.exe" -m pip install torch==2.11.0 transformers==5.23.0 ctranslate2==4.8.5 sentencepiece==0.2.1
& "$ct2BuildEnv/Scripts/python.exe" -m core.translation.build_live_ct2 --download
```

PyTorch và Transformers chỉ dùng trong môi trường tạo bundle. App đọc các bundle đã chuyển bằng CTranslate2, SentencePiece và Tokenizers. Xem giấy phép khi phân phối các checkpoint. [Mitsua ElanMT](https://huggingface.co/Mitsua/elan-mt-bt-ja-en) · [VinAI Translate](https://huggingface.co/vinai/vinai-translate-en2vi-v2) · [NLLB-200 Distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)

Trong cửa sổ **Thiết lập Live Trans**:

1. Bấm **Cài nhanh Flash**. Live Trans cài các thư viện Python của dự án, PP-OCRv6 Small (Det và Rec), Mitsua ElanMT, VinAI Translate v2 và **PP-OCRv6 Tiny Det** để định vị phụ đề Text Hook.
2. Khi Flash báo sẵn sàng, bấm **Tiếp tục**. Trên màn hình chính, bấm **Chọn vùng**, khoanh vùng chữ rồi bấm **Bắt đầu** để dịch.
3. Mở lại **Quản lý mô hình** từ màn hình chính để quản lý từng mục trong **Mô hình**, **Bộ chạy** và **Thư viện**. Mở nhóm theo preset hoặc môi trường để xem các bản lượng tử, projector Vision, phiên bản và tình trạng cài đặt. Nút **Cài nhanh Flash** chỉ hiện trong lần thiết lập ban đầu.

Những lần sau, mở PowerShell tại thư mục dự án và chạy lại `py -3.12 main.py`.

## Cách sử dụng

Mở **Hướng dẫn** ngay dưới **Quản lý mô hình** để xem cách bắt đầu, chọn mức dịch theo cấu hình máy và xử lý lỗi ngay trong Live Trans.

### Dịch một vùng trên màn hình

1. Chọn **Dịch vùng màn hình**.
2. Bấm **Chọn vùng** rồi kéo chuột quanh đoạn chữ cần dịch. Bấm **Toàn màn hình** để quay về chế độ quét cả màn hình chính.
3. Bấm **Bắt đầu** và chờ bản dịch xuất hiện.

### Dịch trong một cửa sổ

1. Chọn **Dịch cửa sổ để quay** rồi bấm **Chọn cửa sổ** và chọn ứng dụng nguồn.
2. Nếu chỉ cần dịch hộp thoại hoặc phụ đề, bấm **Chọn vùng** rồi kéo chuột trong cửa sổ nguồn. Dùng **Toàn cửa sổ** để bỏ giới hạn vùng.
3. Bấm **Bắt đầu** rồi chuyển sang cửa sổ nguồn để xem phụ đề. Với game, hãy dùng chế độ cửa sổ hoặc cửa sổ không viền.

Phím backtick (`` ` ``) dùng để bắt đầu hoặc dừng dịch. Bấm **Xóa đè** để xóa phụ đề đang hiển thị hoặc **Hủy** để thoát thao tác chọn vùng.

### Text Hook cho game Windows

1. Mở game ở chế độ cửa sổ hoặc cửa sổ không viền. Bật **Text Hook** trong Live Trans. Bấm **Chọn cửa sổ game** hoặc **Chọn game (.exe)**.
2. Bấm **Bắt đầu**, trở lại game và chuyển qua một vài câu thoại. Trong **Chọn luồng chữ**, tìm luồng có phần xem trước khớp với lời thoại rồi bấm **Dịch luồng này**. Live Trans ghi nhớ lựa chọn cho lần mở game sau.
3. Bản dịch hiện trên cửa sổ game. Khi phát hiện được vị trí hộp thoại, phụ đề có thể hiện tại vị trí đó. Nếu thiếu tọa độ, phụ đề hiện gần đáy cửa sổ.

Live Trans dùng bộ Text Hook Frida tích hợp (`core/hook/`) để lấy chữ trực tiếp từ các game Windows x86 và x64 trên nhiều engine phổ biến, đồng thời tự động khóa kết nối trước khi chạm vào tiến trình nếu phát hiện Anti-Cheat:

- **Engine phổ biến & đa nền tảng:** **Unity**, **Unreal Engine**, **Godot**, **NW.js / Electron**, **.NET / MonoGame**, **Ren'Py**, **Kirikiri 2 / Z**, **Artemis**, **RPG Maker (RGSS)**.
- **Engine Visual Novel cổ điển (Windows x86/x64):** **NScripter / ONScripter / Ponscripter**, **Softpal / Pal**, **ExHIBIT**, **AdvHD / WillPlus**, **BGI / Ethornell**, **CatSystem2**, **SiglusEngine**, **RealLive**, **YU-RIS**, **QLIE**, **Majiro**, **LucaSystem**, **NeXAS**, **CMVS**, **SystemNNN**.
- **Tầng dự phòng dùng chung:** **Win32 GDI** (`TextOut` / `ExtTextOut` / `GetGlyphOutlineA/W`), **FreeType / SDL_ttf**, và cơ chế **Tự dò bằng OCR** (`auto_discover`, hỗ trợ cả hàm x86 Delphi `eax`).

Text Hook hỗ trợ **hai luồng chữ song song** (ví dụ lời thoại và khung lựa chọn) cùng luồng tên người nói riêng, và dùng chung bước chuẩn hóa chữ lẫn bộ dịch với OCR. **PP-OCRv6 Tiny Det** định vị phụ đề và được cài cùng **Cài nhanh Flash**. Khi cập nhật từ bản cũ, nếu thiếu Tiny Det hoặc thư viện Frida, app sẽ hướng dẫn mở **Quản lý mô hình** để cài bổ sung trước khi tiếp tục. Với cấu hình dịch có ngữ cảnh, phiên Hook sử dụng số lượt thoại đã chọn trong **Cài đặt**. ATRI có bộ lọc riêng để loại các bản sao của cùng lời thoại. Khả năng bắt chữ còn tùy từng bản build, cơ chế bảo vệ hoặc yêu cầu quyền hệ thống/locale Nhật của từng game; khi Hook chưa tìm được luồng chữ phù hợp, tắt **Text Hook** để trở lại OCR.

Text Hook cần **Microsoft Visual C++ v14 Redistributable (x64)** trên Windows cho cả game x86 và x64. Nếu thiếu, mở **Quản lý mô hình → Thư viện → Windows**, chọn mục Visual C++ và bấm **Mở trang tải**. Sau khi cài, bấm **Kiểm tra** để cập nhật trạng thái. [Bộ cài chính thức của Microsoft](https://aka.ms/vc14/vc_redist.x64.exe)

### Dịch nhiều vùng và giữ ngữ cảnh

Chọn từ một đến ba vùng trong **Cài đặt**. Trên màn chính, chọn vùng theo thứ tự và dùng khung xem trước để kiểm tra vị trí. Bạn có thể sửa từng vùng riêng. Vùng trống hoặc chưa đổi chữ được bỏ qua, còn bản dịch mới hiện ngay tại vùng tương ứng.

Với **High** trở lên, các vùng dùng chung một phiên Qwen. Để Crop 1 đọc tên nhân vật, tạo slot quy tắc có dòng đầu là `Vai trò: Tên người nói` rồi gán slot đó cho Crop 1. Crop 2 mặc định xử lý lời thoại và dùng tên đã đọc khi dịch. Có thể viết `Vai trò: Lời thoại` để chỉ định rõ vai trò này trong một slot. Khi có chỉ dẫn khác nhau, quy tắc riêng được ưu tiên cho vùng đang dịch.

Ngữ cảnh mặc định giữ hai lượt thoại gần nhất, gồm tên người nói, câu gốc và bản dịch. Trong **Cài đặt**, bạn có thể tăng lên tối đa 50 lượt hoặc tắt lịch sử. Dùng **Xóa ngữ cảnh** trên màn chính khi bắt đầu đoạn hội thoại mới.

### Chất lượng bản dịch và cache

OCR, Text Hook và Vision dùng chung chính sách kiểm tra kết quả và cache phù hợp với khả năng từng luồng; các bộ dịch CT2/pivot cũng được chuẩn hóa đầu vào và kiểm tra kết quả. Cache giữ các khác biệt mang nghĩa như ranh giới từ tiếng Anh, dấu nháy trong `can't`, số và dấu ngoặc độc thoại. Chống nhiễu OCR không còn dựa riêng vào phần trăm giống nhau: chỉ giữ một nhóm hẹp lỗi dấu kana khi các dòng chồng cùng vị trí. Đây vẫn là heuristic, không phải phép kiểm tra tương đương ngữ nghĩa.

Cache hội thoại tính cả lịch sử được cung cấp, người nói, quy tắc và thuật ngữ. Câu đang hiển thị ổn định vẫn được giữ; câu xuất hiện lại sau khi ngữ cảnh đổi có thể cần dịch lại. Vision Fast không dùng cache theo câu gốc vì không trả về văn bản gốc.

Kết quả rỗng, lộ thẻ suy luận, lặp bất thường hoặc xác định bị cắt do hết token không được lưu như bản dịch hoàn chỉnh. CT2 và NLLB Custom loại riêng phần tử chưa hoàn chỉnh, giữ đúng thứ tự batch. Sai lệch số hoặc thuật ngữ chỉ là dấu hiệu nghi vấn, không tự động thay nội dung hay gọi thêm LLM. **Kịch bản** vẫn ưu tiên bản dịch đã lưu; các bộ lọc này không thay thế việc kiểm tra ý nghĩa bởi người đọc.

Để chạy phép đo cục bộ có thể lặp lại, dùng `py -3.12 scripts/benchmark_translation_quality.py --engine qwen --model 4b` hoặc `--engine pivot`. Script dùng cấu hình đo riêng, không ghi lại cài đặt ứng dụng; xuất JSON gồm câu gốc, bản dịch, thời gian, hai lượt làm nóng cho mỗi lần lặp và p95 theo nearest rank. Đây là thời gian engine, không phải độ trễ từ game đến overlay; JSON có thể chứa nội dung riêng tư nếu thay tập câu mẫu.

### Dùng từ điển game để giữ đúng tên nhân vật

Live Trans tự tra từ điển sau OCR. Nếu cả dòng khớp một tên đã lưu, app hiện thẳng cách viết đó. Nếu tên nằm trong câu, Qwen nhận câu gốc và cách viết đã lưu để dịch cả câu.

1. Chọn **Dịch vùng màn hình** hoặc chọn cửa sổ game trước. Tắt **Text Hook**. Trong **Cài đặt**, dùng OCR văn bản với Qwen, ví dụ mức **High**, và tắt **Vision**. Mở **Nâng cao**, bật **Bật từ điển game** rồi bấm **Từ điển game**.
2. Nếu dịch vùng màn hình, bấm **Tạo từ điển** hoặc chọn từ điển đã có, rồi bấm **Dùng từ điển này** nếu trạng thái chưa hiện **Đang dùng cho vùng màn hình**. Nếu dịch theo cửa sổ, chọn mục ghi tên cửa sổ game.
3. Dán danh sách vào **Tên và biệt danh**, mỗi dòng theo mẫu `tên gốc = tên muốn hiển thị`.

   ```text
   カレンブーケドール = Curren Bouquetd'or
   ブーケ = Bouquet
   ```

   Bấm **Lưu từ điển**. Nếu app báo lỗi, sửa dòng được chỉ ra rồi lưu lại. Đóng cửa sổ từ điển và bấm **Lưu** trong **Cài đặt** để bật tính năng khi dịch.
4. Trên màn hình chính, bấm **Chọn vùng**, khoanh hộp thoại rồi bấm **Bắt đầu**.

Qwen dùng các lượt thoại trước khi **Lượt thoại trong ngữ cảnh** lớn hơn 0. Đặt về **0** để dịch từng câu mà vẫn dùng từ điển.

Nếu trong crop có đúng một dòng tên khớp từ điển, nằm ngay phía trên và cùng cột với lời thoại, Qwen nhận tên đó làm ngữ cảnh người nói. Khi có nhiều tên hoặc vị trí không rõ ràng, app không tự chọn một người nói. Nếu muốn chỉ rõ ai đang nói, chọn vùng dịch trước rồi mở **Cài đặt → Nâng cao → Ô tên người nói**. Bấm **Đánh dấu ô tên** cạnh crop cần chỉnh rồi khoanh riêng ô tên. Nếu tên có vùng riêng, có thể gán cho vùng đó một quy tắc có dòng đầu là `Vai trò: Tên người nói`.

Để sửa cách viết, đổi phần bên phải dấu `=` rồi bấm **Lưu từ điển**. Để bỏ một tên, xóa dòng đó rồi lưu lại. **Xóa từ điển** sẽ xóa toàn bộ từ điển đang chọn sau khi bạn xác nhận.

### Dùng kịch bản cho lời thoại có sẵn

Khi bạn đã có bản dịch chuẩn cho một số câu thoại cố định, menu hoặc đoạn mở đầu của game, tính năng **Kịch bản** giúp hiển thị ngay câu dịch đã lưu mà không cần gọi mô hình dịch. Tính năng này hỗ trợ mọi mức từ **Flash** đến **Singularity**, hoạt động trên cả **OCR văn bản**, **Qwen Vision** và **Text Hook**.

1. Mở **Cài đặt → Nâng cao**, bật **Bật kịch bản** (ứng dụng sẽ tự tắt **Từ điển game**) rồi bấm **Kịch bản**.
2. Chọn kịch bản cho game đang dùng:
   - Với chế độ **Dịch cửa sổ** hoặc **Text Hook**, chọn mục mang tên game đang chọn.
   - Với chế độ **Dịch vùng màn hình**, bấm **Tạo kịch bản**, đặt tên rồi bấm **Dùng kịch bản này** (trạng thái hiện **Đang dùng cho vùng màn hình**).
3. Trong ô **Danh sách câu thoại**, nhập mỗi câu trên một dòng theo mẫu `câu gốc = câu dịch mong muốn`. Dùng `\n` ở phần dịch nếu muốn xuống dòng phụ đề (nếu câu gốc có dấu `=` hoặc `\`, viết `\=` hoặc `\\`).

   ```text
   おはよう = Chào buổi sáng
   つづく = Còn tiếp\nHẹn gặp lại ở chương sau
   ```

   Bấm **Lưu kịch bản**, đóng cửa sổ kịch bản rồi bấm **Lưu** trong **Cài đặt** để áp dụng.
4. Khi dịch, câu trùng khớp với kịch bản sẽ hiện tức thì theo nội dung đã lưu; những câu chưa có trong kịch bản vẫn tiếp tục được mô hình dịch bình thường.

Để chỉnh sửa hoặc bỏ bớt câu, cập nhật nội dung trong **Danh sách câu thoại** rồi bấm **Lưu kịch bản**. Nút **Xóa kịch bản** xóa toàn bộ kịch bản đang chọn sau khi xác nhận. Các tệp kịch bản được lưu riêng tại `%LOCALAPPDATA%\Live Trans\scripts\`.

### Chọn mức dịch

Trong **Cài đặt**, chọn mức bằng thanh trượt.

- **Flash** dùng OCR Small cho cả det và rec, Mitsua ElanMT và VinAI Translate v2. Cả hai chặng dịch chạy bằng CTranslate2. Nếu CUDA thiếu runtime hoặc gặp lỗi khi chạy, worker thử CTranslate2 trên CPU.
- **Medium** dùng PP-OCRv6 Medium det và Small rec. NLLB Custom ONNX dịch trực tiếp Nhật → Việt, còn VinAI Translate v2 dịch Anh → Việt. Theo model card, NLLB Custom ONNX **chỉ dành cho mục đích nghiên cứu**. Tải **NLLB Custom ONNX** và **PP-OCRv6 Medium det** trong **Quản lý mô hình** nếu chưa có. [Điều kiện sử dụng NLLB Custom ONNX](https://huggingface.co/belumind/nllb-trilingual-en-vi-ja-onnx#license)
- **High** dùng OCR Small cho cả det và rec, rồi dùng Qwen3.5-2B Q4_K_M để dịch trực tiếp cả tiếng Nhật lẫn tiếng Anh sang tiếng Việt.
- **Ultra** dùng OCR Small cho cả det và rec, rồi dùng Qwen3.5-4B UD-Q5_K_XL để dịch trực tiếp cả tiếng Nhật lẫn tiếng Anh sang tiếng Việt.
- **Extreme** dùng OCR Small cho det và rec, với Qwen3.5-9B Q4_K_M để dịch Nhật → Việt hoặc Anh → Việt.
- **Ultimate** dùng OCR Small cho det và rec, với Qwen3.8-27B Q4_K_M để dịch Nhật → Việt hoặc Anh → Việt.
- **Singularity** dùng OCR Small cho det và rec, với **Singularity · Live Medium** (`Q4_K_M`, kèm mặc định **Live EAGLE 3 v5**) — mô hình 3,74B chưng cất chuyên biệt cho dịch Nhật/Anh → Việt với bộ từ vựng rút gọn 65.536 token (nhẹ VRAM hơn Ultra, chỉ dịch văn bản, không dùng Vision hoặc Thinking).

Mục **Nâng cao** cho phép chọn riêng det, rec và model Nhật → Anh khi dùng luồng trung gian. **Flash** dịch Nhật → Anh → Việt, còn **Medium** dịch Nhật → Việt trực tiếp. Cả hai gửi đầu vào tiếng Anh thẳng tới VinAI. Các mức từ **High** đến **Singularity** dùng chung tùy chọn context từ **1.000 đến 25.000 token**, mặc định **3.000**, và cùng thư viện quy tắc. Context lớn hơn có thể cần thêm VRAM.

Qwen và Singularity hỗ trợ bộ chạy **llama.cpp Vulkan** (mặc định) và tùy chọn **llama.cpp CUDA 12 (Qwen · NVIDIA)** cho dịch văn bản (và Vision ở các mức High đến Ultimate). Trong **Cài đặt → Nâng cao**, mục **Bộ chạy GPU** cho phép chọn **Tự động**, **Vulkan** hoặc **CUDA 12**. Nếu thiếu bộ chạy, cài mục tương ứng trong **Quản lý mô hình → Bộ chạy**.

Mục **Tăng tốc giải mã** sử dụng mô hình nháp nhỏ để tăng tốc độ sinh chữ mà không giảm chất lượng dịch (các gói tăng tốc đều không bắt buộc):

- Với mức **Ultra (Qwen3.5-4B)**, hỗ trợ 5 lựa chọn trong **Cài đặt → Nâng cao**: **Không**, **DFlash**, **Live EAGLE 3 v1**, **Live EAGLE 3 v2** và **Live EAGLE 3 v3** — tải riêng tại **Quản lý mô hình → Bộ chạy → Tăng tốc Qwen** (tự bỏ qua khi bật **Vision** hoặc **Thinking**).
- Với mức **Singularity (Singularity · Live Medium)**, hỗ trợ **Không**, **Live EAGLE 3 v4** (đủ 5 bản lượng tử `IQ4_XS` đến `Q8_0`) và **Live EAGLE 3 v5** (khớp lượng tử cho `IQ4_XS` và `Q4_K_M`, khuyên dùng) — tải tại **Quản lý mô hình → Bộ chạy → Tăng tốc Singularity**.

Trên thanh bên của cửa sổ chính, thẻ **Hệ thống** hiển thị thanh tải **CPU, GPU, VRAM, RAM** cùng tốc độ/độ trễ của lượt dịch gần nhất (rê chuột để xem chi tiết). Nút **Overlay** bật/tắt thanh HUD nổi trên màn hình game hiển thị **CPU · GPU · VRAM · RAM · t/s · độ trễ (`ms`/`s`)** cho cả chế độ OCR lẫn Text Hook; khi thu nhỏ ứng dụng mà Overlay đang bật, thanh công cụ thu gọn tự ghép thành cụm 2 tầng bám sát ngay bên dưới thanh HUD và kéo di chuyển cùng nhau.

Trong **Nâng cao**, **Lượng tử** chọn bản GGUF của model đang dùng (mặc định là `UD-Q5_K_XL` cho Ultra và `Q4_K_M` cho các mức còn lại). Thanh trượt **Độ sáng tạo (Temperature)** (từ `0.0` đến `1.5`, bước `0.1`, mặc định `0.0`) điều chỉnh độ linh hoạt khi mô hình diễn đạt lời thoại, trong khi vùng tên người nói luôn giữ cố định ở `0.0`; xem thêm gợi ý chọn mốc cho người mới trong mục **Độ sáng tạo (Temperature)** của cửa sổ **Hướng dẫn**. **Thinking** mặc định tắt (hỗ trợ từ High đến Ultimate); khi bật, Live Trans chỉ đưa phần trả lời cuối vào bản dịch. **Vision** hỗ trợ các mức High, Ultra, Extreme và Ultimate với bộ chạy llama.cpp (Vulkan hoặc CUDA 12). Trong **Quản lý mô hình**, cài tệp Vision (`mmproj`) đúng mức đã chọn và **PP-OCRv6 Tiny Det** (cùng **PP-OCRv6 Small Rec** khi bật **Bật kịch bản**). Tiny Det tìm các khung chữ; nếu bật **Bật kịch bản**, app dùng Small Rec khớp nhanh kịch bản trước rồi mới gọi Qwen Vision đọc và dịch ảnh các vùng còn lại. Nếu không có cụm nào được xác nhận, Qwen thử đọc ảnh toàn vùng và app đặt bản dịch ở cuối vùng.

Trong luồng Qwen, mở **Quản lý quy tắc** để lưu từng bộ quy tắc theo slot có tên. Chọn slot hoặc chọn **Không dùng quy tắc**, rồi bấm **Lưu** trong **Cài đặt** để áp dụng ở lần **Bắt đầu** tiếp theo. Các slot được lưu cục bộ trong `config/qwen-rules/`.

Khi Cài đặt báo thiếu model hoặc runtime, đóng cửa sổ đó, mở **Quản lý mô hình** từ màn hình chính rồi tải các mục được liệt kê. Quay lại **Cài đặt** để chọn và lưu mức. Nếu đang dịch, Live Trans dừng phiên hiện tại và dùng cấu hình đã lưu ở lần **Bắt đầu** tiếp theo.

Mục **Giao diện** có hai chế độ. **Tối giản** là mặc định và mở cửa sổ Cài đặt trực tiếp trong app. **Nâng cao** mở giao diện WebView2 với công tắc **Animation**. Sau khi bấm **Lưu**, cửa sổ dùng giao diện đã chọn ở lần mở tiếp theo.

Chế độ **Nâng cao** dùng **pywebview** và **Microsoft Edge WebView2 Runtime**. Xem tình trạng của cả hai trong mục **Thư viện** của **Quản lý mô hình**. Nếu máy thiếu WebView2 Runtime, có thể cài từ [Microsoft](https://developer.microsoft.com/microsoft-edge/webview2/#download-section). Giao diện dùng các file đi kèm app và chạy offline. Nếu WebView2 chưa sẵn sàng, app mở cửa sổ Cài đặt trực tiếp.

### OCR bằng ONNX Runtime

Live Trans chạy PP-OCRv6 bằng ONNX Runtime (`onnxruntime-directml`): mặc định chạy **Tiny** và **Small** trên CPU, còn **Medium** tự dùng GPU DirectML (tự lùi về CPU nếu thiết bị không hỗ trợ). Trong **Cài đặt Live Trans → Nâng cao**, chọn **Tiny**, **Small** hoặc **Medium** riêng cho **Dò vùng chữ (det)** và **Đọc nội dung (rec)**. **Tiny Rec** thiếu hiragana và katakana. Với chữ Nhật, chọn **Small Rec** hoặc **Medium Rec**. Bạn có thể kết hợp **Tiny Det + Small Rec**. Nếu muốn dùng **Tiny Rec**, cài model này trong **Quản lý mô hình → Mô hình → OCR bổ sung**.

Ở các mức từ **High** đến **Singularity**, khi tắt Vision, app nạp cặp Det/Rec đã chọn trong lúc mô hình dịch khởi động. Khi bật Vision (từ High đến Ultimate), app dùng **Tiny Det** để tìm vùng chữ (kèm **Small Rec** nếu bật **Bật kịch bản** để khớp kịch bản trước) rồi gọi Qwen đọc ảnh.

App và Setup không cần PyTorch. PP-OCRv6 luôn dùng ONNX Runtime, kể cả khi `.env` còn cấu hình OCR cũ. Có thể cài thêm cuBLAS trong **Thư viện** để tăng tốc dịch CTranslate2 trên CUDA.

## Ảnh minh họa

Phụ đề tiếng Việt phủ trực tiếp trên lời thoại tiếng Nhật, tiếng Anh và thanh HUD theo dõi hệ thống trong game.

<p>
  <img src="images/demo-jp-visual-novel.png" alt="Dịch lời thoại visual novel tiếng Nhật kèm HUD hiệu năng" width="48%">
  <img src="images/demo-en-stardew-valley.png" alt="Dịch hội thoại tiếng Anh trong Stardew Valley kèm HUD hiệu năng" width="48%">
</p>
<p>
  <img src="images/demo-indie-game.png" alt="Phụ đề tiếng Việt phủ trực tiếp trên lời thoại trong game indie" width="48%">
  <img src="images/demo-umamusume.png" alt="Bản dịch tiếng Việt hiển thị trên hộp thoại tiếng Nhật trong game" width="48%">
</p>

### Biểu đồ hiệu năng

Theo dõi CPU, GPU, VRAM, RAM, tốc độ (`token/s`) và độ trễ của từng lượt dịch theo thời gian thực.

![Cửa sổ biểu đồ hiệu năng của Live Trans](images/performance-charts.png)

## Xử lý lỗi thường gặp

- **PowerShell báo không nhận lệnh `py`** — đóng và mở lại PowerShell sau khi cài Python. Nếu vẫn lỗi, chạy lại bộ cài Python để bật Python Launcher.
- **Không tìm thấy `main.py`** — mở đúng thư mục đã giải nén rồi gõ `powershell` ở thanh địa chỉ. Bạn có thể dùng `Get-ChildItem main.py` để kiểm tra.
- **Tải thư viện hoặc mô hình bị gián đoạn** — kiểm tra mạng và dung lượng ổ đĩa, sau đó dùng **Thử lại** trong cửa sổ thiết lập.
- **Bản dịch đầu tiên xuất hiện chậm** — ứng dụng cần nạp mô hình. Thu hẹp vùng quét quanh phần chữ cần dịch để giảm lượng hình ảnh phải xử lý.
- **Không thấy phụ đề ở chế độ cửa sổ** — khôi phục cửa sổ nguồn nếu đang thu nhỏ và đưa nó lên trước. Nếu bố cục thay đổi sau khi chỉnh kích thước, hãy chọn lại vùng.

## Mô hình và giới hạn

1. **PP-OCRv6** phát hiện vùng chữ và đọc nội dung trong ảnh. Mặc định dùng Small cho cả hai bước. [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
2. **Mitsua ElanMT** hoặc **NLLB-200 Distilled 600M** dịch tiếng Nhật sang tiếng Anh. NLLB là lựa chọn bổ sung, tải khoảng 1,26 GB bản CTranslate2 float16 và không cần PyTorch. Meta phát hành NLLB theo giấy phép **CC BY-NC 4.0** cho mục đích nghiên cứu. [Mitsua ElanMT](https://huggingface.co/Mitsua/elan-mt-bt-ja-en) · [NLLB-200 Distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
3. **VinAI Translate v2** dịch sang tiếng Việt từ văn bản tiếng Anh gốc hoặc từ kết quả Nhật → Anh của model đã chọn. Trọng số model được phát hành theo giấy phép **AGPL-3.0**. [VinAI Translate v2 trên Hugging Face](https://huggingface.co/vinai/vinai-translate-en2vi-v2)
4. **Qwen & Singularity** chạy cục bộ qua llama.cpp (Vulkan hoặc CUDA 12 tùy chọn). Các tệp GGUF nằm trong `model/`. Bản `Q4_K_M` khoảng 1,31 GB cho 2B, 2,74 GB cho 4B (bản mặc định `UD-Q5_K_XL` của mức Ultra khoảng 3,25 GB), 5,68 GB cho 9B, 19,4 GB cho 27B và 2,35 GB cho **Singularity · Live Medium** (3,74B). Với Qwen 4B, có thể tải thêm mô hình tăng tốc tùy chọn **DFlash** hoặc **Live EAGLE 3 v1 / v2 / v3**; với Singularity, có thể tải **Live EAGLE 3 v4 / v5**. [2B của SoAIHQ](https://huggingface.co/SoAIHQ/Qwen3.5-2B-GGUF) · [4B của Unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) · [4B Vision của ggml-org](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) · [9B của Unsloth](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) · [27B của ggml-org](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) · [Singularity · Live Medium](https://huggingface.co/wew571/Qwen3.5-4B-Live-Trans) · [Live EAGLE 3 (v1–v5)](https://huggingface.co/wew571/Qwen3.5-4B-Eagle3-Live-Trans)
5. **NLLB Custom ONNX** dùng bản INT8 chạy trên CPU qua ONNX Runtime, tải khoảng 1,9 GB. Model card ghi chỉ dùng cho nghiên cứu. [NLLB Custom ONNX trên Hugging Face](https://huggingface.co/belumind/nllb-trilingual-en-vi-ja-onnx)

Chữ nhỏ, phông cách điệu hoặc nền phức tạp có thể làm OCR đọc sai và ảnh hưởng đến bản dịch. Văn bản chỉ có chữ Hán có thể được nhận nhầm là tiếng Nhật. Tốc độ phụ thuộc vào phần cứng và vùng quét. OCR chạy bằng ONNX Runtime (CPU cho Tiny/Small, tự bật GPU DirectML cho Medium), còn Qwen mặc định dùng Vulkan (hoặc CUDA 12 tùy chọn).

## Cấu hình tùy chọn

Bạn có thể tạo tệp `.env` trong thư mục chứa `main.py` để đặt các biến sau:

- `LIVE_CAPTURE_FPS` đặt tốc độ chụp màn hình thành `30` (mặc định) hoặc `60`.
- `HF_HOME` hoặc `HF_HUB_CACHE` đổi vị trí lưu mô hình dịch. Mặc định, mô hình dịch nằm trong `models/hub/` và mô hình OCR nằm trong `models/live-ocr/`.
- `LIVE_PYTHONPATH` chỉ định đường dẫn đến bộ thư viện xử lý riêng. Nếu dùng tùy chọn này, hãy cài các gói xử lý vào đường dẫn đã chọn.

### Cài thư viện thủ công

Nếu cần cài bằng dòng lệnh, chạy các lệnh sau trong thư mục dự án rồi mở lại `main.py` để thiết lập mô hình.

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m pip install --no-deps -r requirements-nodeps.txt
py -3.12 -m pip install --target models/live-runtime -r requirements-live.txt
py -3.12 main.py
```

## Cấu trúc dự án

- [`main.py`](main.py) kiểm tra thiết lập và mở ứng dụng.
- [`frontend/`](frontend/) chứa giao diện (`ui.py`, `settings/`, `live/`, `setup/`, `guide/`), công cụ chọn vùng và lớp phụ đề.
- [`core/`](core/) xử lý chụp cửa sổ, Text Hook Frida (`hook/`), OCR (`ocr/`), dịch (`translation/`), phiên trực tiếp (`live/`), cài đặt (`settings/`), từ điển/kịch bản (`game/`) và tải mô hình (`setup/`).
- [`tests/`](tests/) chứa các bài kiểm thử phân theo từng nhóm chức năng.
- `config/` *(tự tạo khi chạy)* lưu cài đặt ứng dụng, quy tắc Qwen, cấu hình Text Hook và trạng thái cập nhật (tách riêng khỏi `models/`).

## Ghi nhận nguồn & Giấy phép

Live Trans được phát hành theo giấy phép [Apache-2.0](LICENSE). Bộ Text Hook của ứng dụng sử dụng thư viện [Frida](https://frida.re/) (giấy phép **wxWindows Library Licence 3.1**, tương thích phân phối thương mại và Apache-2.0).

VinAI Translate được giới thiệu trong bài báo *A Vietnamese-English Neural Machine Translation System* của Nguyen và cộng sự, INTERSPEECH 2022. [Thông tin trích dẫn](https://huggingface.co/vinai/vinai-translate-en2vi-v2)
