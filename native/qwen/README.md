# Thử C++ EAGLE 3 trong Live Trans

Bản chạy trên Windows x64 tự chọn C++ khi có `core/translation/qwen_bridge_v6.dll` và cấu hình tương thích. Mở app bằng `py -3.12 main.py` hoặc bản cài đặt. Sau một lượt dịch văn bản, rê chuột lên thanh token. Nhãn **C++ EAGLE 3** / **C++** (Vulkan) hoặc **C++ CUDA EAGLE 3** / **C++ CUDA** cho biết worker đang dùng DLL native, còn **HTTP** là llama-server.

- Hỗ trợ tất cả model Qwen3.5 / Qwen3.8 văn bản (2B, 4B, 9B, 27B, mọi lượng tử hóa đã ghim trong app) với EAGLE 3 v1/v2/v3 (trên 4B) hoặc tắt model nháp, mọi mức context hợp lệ, và cả backend Vulkan lẫn CUDA (tắt Thinking, Vision và DFlash). Cần runtime b13024 đã cài. Trên NVIDIA kiểm tra VRAM trước khi mở; trên GPU AMD/Intel (Vulkan) kiểm tra VRAM trực tiếp qua `ggml.dll` trong tiến trình con, nếu thiếu VRAM cho full-offload thì tự chuyển về `llama-server --fit`. Hỗ trợ văn bản OCR và Text Hook qua cùng worker. Tên nhân vật dùng greedy. Lời thoại dùng nhiệt độ trong cài đặt.
- Khi thiếu DLL, sai ABI, khởi tạo lỗi hoặc cấu hình khác, app tiếp tục dùng llama-server. Nếu tiến trình C++ lỗi trước khi trả chữ, worker thử lại qua HTTP. Khi đã phát một phần, bỏ kết quả dở và dùng HTTP ở lượt kế. Tác vụ hủy ngắt trực tiếp cả prefill và decode qua `abort_callback` và không tự dịch lại.
- Tiến trình con riêng (`qwen_native_host.py`, chạy qua `subprocess.Popen -E -s -u` với `CREATE_NO_WINDOW`) sở hữu cả model chính và model nháp. Worker gắn tiến trình vào Windows Job Object để thu hồi tài nguyên khi worker bị kết thúc. Lịch sử chỉ tận dụng trạng thái nếu dãy token cũ khớp chính xác phần đầu của prompt mới. Mọi bản dịch vẫn qua khâu kiểm tra đầu ra và quản lý lịch sử hiện có của Qwen.
- Muốn đối chứng, chạy hai dòng sau trong một cửa sổ PowerShell mới. Đóng cửa sổ này để bỏ biến môi trường. Không cần sửa cấu hình đã lưu.

```powershell
$env:LIVE_QWEN_NATIVE = '0'
py -3.12 main.py
```

## Build và kiểm tra

Chạy từ thư mục gốc với VS 2022 Build Tools x64 (tự tìm qua `vswhere`) và Python 3.12. Script tự cache và kiểm SHA-256 header llama.cpp b13024 cùng danh sách export cố định trong `llama_b13024.def` (không cần cài sẵn thư mục `models` lúc build) và được gọi tự động trong `installer/build.ps1`.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File native/qwen/build.ps1
py -3.12 -m pytest -q tests/translation
py -3.12 -X utf8 benchmarks/qwen_native/live.py
py -3.12 -X utf8 benchmarks/qwen_native/probes.py --combined
```

`live.py` đọc thiết lập hiện tại, gửi bảy lượt lịch sử gần nhất và yêu cầu cấu hình tương thích. `probes.py` cần psutil và nvidia-smi, chạy trực tiếp trong cùng tiến trình để kiểm tra trạng thái bộ nhớ, đổi prompt, lịch sử, hủy và giới hạn token.

## Đo trong worker ngày 16/12/2026

RTX 3050 Laptop 6 GB, Vulkan b13024, 4B Q4_K_M, EAGLE 3 v3, context 2500, nhiệt độ 0,7, dùng quy tắc đang lưu. Thứ tự HTTP, C++, C++, HTTP. Mỗi phiên prepare rồi gửi 15 câu Nhật và Anh, bỏ ba câu đầu để đo nóng. Mỗi cấu hình có 24 lượt đo, mỗi câu một lần gọi, không dùng lại bản dịch. P50 và p95 lấy phần tử thứ ceil(p × n) sau khi sắp tăng.

| Đường dịch | Mở đến hết câu đầu (giây) | Chữ đầu p50 / p95 (ms) | Xong câu p50 / p95 (ms) |
|---|---|---|---|
| HTTP EAGLE 3 | 4,96 / 4,80 | 180,1 / 200,4 | 305,5 / 401,0 |
| C++ EAGLE 3 | 4,02 / 4,00 | 51,1 / 58,4 | 167,1 / 243,2 |

Đo đến callback đầu và khi LiveModelClient nhận kết quả, có IPC và stream. Không đo chụp hình, nhận dạng chữ hay vẽ overlay. Nhiệt độ khác 0 khiến đầu ra, số token và lịch sử phát sinh có thể khác nhau. Các lần chạy có khác biệt xưng hô. Chưa đánh giá độ chính xác bằng bộ tham chiếu hay chơi game lâu. Bản thử trong cùng tiến trình vẫn có RSS tăng sau nhiều lần đóng mở, nên app tách tiến trình. Xem thêm [thử nghiệm greedy không có lịch sử](../../benchmarks/qwen_native/EAGLE3.md).
