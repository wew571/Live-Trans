# Prototype Rust cho CropOcrGate

Đo ngày 15/12/2026 trên Intel Core i5-12450HX, Windows x64 MSVC, Rust 1.100.1, Python 3.12.10, NumPy 2.3.5 và OpenCV 4.13.0. Mốc đối chứng là `core/ocr/live_ocr_gate.py` tại `488004a`. DLL chỉ dùng cho benchmark trên CPU đã build. App và installer không nạp DLL này.

## Chạy lại từ thư mục gốc

```powershell
cargo rustc --manifest-path benchmarks/ocr_rust/Cargo.toml --release --locked --offline -- -C target-cpu=native
py -3.12 benchmarks/ocr_rust/benchmark.py
```

Ảnh mặc định là `outputs/stella_current_dialogue.png` có SHA-256 `caf6456de4d7c7cc2a1aaece35f5e80b2bf4a9f249dea8675a386920ed29db2e`, nằm ngoài Git. Có thể truyền `--image` với ảnh khác từ 1920×1080, kết quả phụ thuộc nội dung. Dữ liệu từng mẫu theo ns được ghi vào `target/timings.json`. Dùng `--out` để lưu lần đo khác.

## Kết quả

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

Benchmark đối chiếu 1.848 trường hợp, gồm cả đường dự phòng NumPy cho ảnh rất nhỏ, kiểm tra mask từng pixel, quyết định so ảnh, hai điểm tương đồng và so trạng thái qua 9 khung mỗi kích thước. Bộ test bên dưới đạt 134/134 với NumPy và 134/134 với Rust trong một tiến trình test riêng.

```powershell
py -3.12 -m pytest -q tests/ocr/test_live_ocr_gate.py tests/live/test_live_translation.py tests/live/test_live_ocr_flow.py tests/live/test_live_vision_flow.py
py -3.12 -c "import pytest; from benchmarks.ocr_rust import benchmark as b; from core.ocr import live_ocr_gate as gate; gate._stroke_edge_mask=b.edge; gate._stroke_similarity=b.similarity; gate.CropOcrGate._different=b.different; raise SystemExit(pytest.main(['-q','tests/ocr/test_live_ocr_gate.py','tests/live/test_live_translation.py','tests/live/test_live_ocr_flow.py','tests/live/test_live_vision_flow.py']))"
```

DLL nhận con trỏ tới buffer liên tục. Wrapper giữ mảng sống trong lúc gọi, chuyển vùng có stride thành bản liên tục và dùng NumPy cho định dạng ngoài phạm vi. Đây là prototype cho dữ liệu do harness tạo. Trước khi phát hành cần đánh giá thêm trên khung hình game liên tiếp, CPU khác và bản build có mức tập lệnh tương thích với máy đích.
