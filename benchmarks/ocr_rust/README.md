# Rust và NumPy trong CropOcrGate

Ứng dụng ưu tiên `core/ocr/live_ocr_gate_v1.dll` trên Windows x64. Khi thiếu DLL, sai ABI hoặc dữ liệu không phù hợp, ứng dụng dùng NumPy. Bản cài đóng gói DLL được build từ đúng commit phát hành. Máy build cần Rust có target `x86_64-pc-windows-msvc` (edition 2024) và MSVC Build Tools. Người dùng bản cài không cần Cargo.

## Đo OCR và dịch sau tích hợp

Ngày 15/12/2026, so sánh cùng working tree trước và sau khi tích hợp trên i5-12450HX, RTX 3050 Laptop 6 GB, Windows x64, Python 3.12.10. Trước tích hợp dùng NumPy ở `2e9afd7` kèm các chỉnh sửa cục bộ có sẵn của luồng dịch. Sau tích hợp dùng DLL release x86-64 phổ thông. Mỗi ô là p50 / p95 tính bằng ms, làm tròn lên vị trí p × N.

| Luồng và kích thước | Trước, đến bản cuối | Sau, đến bản cuối | Trước, đến chữ đầu | Sau, đến chữ đầu |
|---|---:|---:|---:|---:|
| Flash 1280×240 | 157,7 / 187,1 | 157,4 / 181,4 | — | — |
| Flash 1920×1080 | 314,4 / 350,5 | 266,1 / 296,6 | — | — |
| Qwen 1280×240 | 320,1 / 374,0 | 310,5 / 381,4 | 211,6 / 261,2 | 202,6 / 252,4 |
| Qwen 1920×1080 | 442,8 / 528,0 | 407,2 / 476,3 | 337,6 / 383,2 | 302,6 / 387,3 |

- Phát lại ảnh dựng bằng MS Gothic 48 px, 60 FPS, đổi một ô nền 40×24 ở lần lấy mẫu thứ hai. Dùng `LiveTranslationSession`, OCR PP-OCRv6 Small det/rec, worker thật, lấy mốc đầu lúc capture nhận ảnh mới và mốc cuối khi poll nhận bản dịch. Phép đo bao gồm kiểm tra ảnh, IPC, OCR và dịch. Chưa đo thao tác chụp cửa sổ game và vẽ overlay.
- Flash dùng CTranslate2 với Mitsua → VinAI cho tiếng Nhật, VinAI cho tiếng Anh. Qwen 3.5 4B Q4_K_M yêu cầu Vulkan, EAGLE 3 v3, context 3000, nhiệt độ 0, tắt thinking, không thêm rule và lịch sử. Không ghi telemetry xác nhận thiết bị CT2 hoặc trạng thái draft thực tế.
- Hai phiên mới cho mỗi tổ hợp và mỗi phiên bản, đảo thứ tự engine ở vòng hai. Mỗi phiên loại lượt đầu khởi động và hai lượt làm nóng, đo 10 câu Nhật và 10 câu Anh. Tổng 40 mẫu mỗi ô. Mỗi lượt đo có 1 yêu cầu OCR, 1 yêu cầu dịch. Cả 160 cặp đầu ra khớp nhau. Phép đối chiếu không đánh giá độ chính xác ngữ nghĩa.
- Trung vị trước OCR trên Full HD giảm từ 76,7 xuống 29,6 ms với Flash và từ 79,7 xuống 30,0 ms với Qwen. Vùng nhỏ giảm khoảng 6 ms ở cả hai luồng. P95 bản cuối của Qwen vùng nhỏ tăng 2%, p95 chữ đầu Full HD tăng 1,1%. Cần thận trọng với phần đuôi vì mỗi nhóm chỉ có 40 mẫu.
- Thời gian lượt đầu (giây, từng phiên trước → sau) gồm Flash vùng nhỏ 2,57 và 2,39 → 2,56 và 2,58, Flash Full HD 2,72 và 2,49 → 2,69 và 2,70, Qwen vùng nhỏ 9,42 và 5,51 → 5,33 và 5,36, Qwen Full HD 6,07 và 6,98 → 5,99 và 5,98. Chỉ có hai lần khởi động cho mỗi nhóm và bộ nhớ đệm hệ điều hành có thể khác nhau.

## Build cho bản chạy từ source và đo riêng ba hàm

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\native\ocr_gate\build.ps1
py -3.12 benchmarks/ocr_rust/benchmark.py
```

Ảnh mặc định là `outputs/stella_current_dialogue.png` có SHA-256 `caf6456de4d7c7cc2a1aaece35f5e80b2bf4a9f249dea8675a386920ed29db2e`, nằm ngoài Git. Có thể truyền `--image` với ảnh khác từ 1920×1080, kết quả phụ thuộc nội dung. Dữ liệu từng mẫu theo ns được ghi vào `target/timings.json`. Dùng `--out` để lưu lần đo khác.

## Kết quả prototype trước tích hợp

Số liệu bên dưới dùng Rust 1.100.1 với target-cpu=native, NumPy 2.3.5, OpenCV 4.13.0. Lệnh hiện tại đo lại bằng DLL phổ thông và wrapper của ứng dụng.

Mỗi ô là **p50 / p95 (ms)** cho lần gọi `CropOcrGate.observe` thứ hai. Mỗi vòng có 5 lần làm nóng và 100 mẫu cho từng phương án, xáo thứ tự gọi theo seed 3050. Gộp 3 vòng, lấy giá trị thứ 150 và 285 sau khi sắp tăng dần. Tính cả chi phí gọi DLL qua ctypes, trả mảng và sao chép trong observe. Loại thời gian nạp DLL, đọc ảnh, khởi tạo trạng thái và lần observe đầu.

| Vùng và tình huống | NumPy | Rust tạo mask | Rust mask + so ảnh | Rust cả ba hàm |
|---|---:|---:|---:|---:|
| 1280×240 ổn định | 0,346 / 0,611 | 0,356 / 0,734 | 0,148 / 0,392 | 0,143 / 0,415 |
| 1280×240 chuyển động | 5,881 / 8,216 | 1,488 / 2,692 | 1,119 / 1,976 | 0,803 / 1,480 |
| 1920×1080 ổn định | 5,501 / 6,589 | 5,528 / 6,574 | 1,893 / 2,458 | 1,869 / 2,558 |
| 1920×1080 chuyển động | 53,407 / 56,810 | 17,180 / 18,768 | 13,152 / 14,293 | 6,433 / 7,135 |

Ảnh gốc được cắt từ góc trái trên về Full HD. Vùng nhỏ dùng x=320..1599 và y=740..979. Thêm một dòng tiếng Anh bằng OpenCV, sau đó lặp lại cùng khung hoặc đổi một ô nền 30×20 ở mốc mô phỏng 16 ms. Đây là trường hợp sau khi xuất hiện chữ mới, chưa phải phát lại video game. Bước này chạy trước nhận dạng, độc lập với model dịch. Chưa đo capture, inference, IPC của app, render, TTFT hoặc FPS.

Với chuyển động Full HD, p50 từng vòng của NumPy là 53,479 / 53,440 / 53,233 ms và Rust cả ba hàm là 6,431 / 6,439 / 6,415 ms. Với vùng nhỏ ổn định, thay riêng hàm tạo mask cho p95 cao hơn 20% so với NumPy. Nhánh này dừng trước khi gọi hàm tạo mask, nên chênh lệch đó không thể quy cho tốc độ tính mask. Khi thay cả ba hàm, p95 giảm ở cả bốn tình huống.

## Kiểm tra tính đúng

Benchmark đối chiếu 1.848 trường hợp, gồm cả đường dự phòng NumPy cho ảnh rất nhỏ, kiểm tra mask từng pixel, quyết định so ảnh, hai điểm tương đồng và so trạng thái qua 9 khung mỗi kích thước. Kiểm tra cả bản có DLL và bản dự phòng trong hai tiến trình riêng.

```powershell
py -3.12 -m pytest -q tests/ocr/test_live_ocr_gate.py tests/ocr/test_native_gate.py tests/live/test_live_translation.py tests/live/test_live_ocr_flow.py tests/live/test_live_vision_flow.py
py -3.12 -c "import pytest; from core.ocr import live_ocr_gate as gate; gate._native=None; raise SystemExit(pytest.main(['-q','tests/ocr/test_live_ocr_gate.py','tests/live/test_live_translation.py','tests/live/test_live_ocr_flow.py','tests/live/test_live_vision_flow.py']))"
```
