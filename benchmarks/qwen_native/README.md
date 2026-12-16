# Mục 7 · Qwen 4B gọi trực tiếp llama.cpp trên Vulkan

Xem [thử nghiệm tiếp theo với DLL + EAGLE 3 v3](EAGLE3.md) để đối chiếu cả bốn cấu hình và câu dài.

Ngày 16/12/2026 · [Kế hoạch](../../docs/ke-hoach-toi-uu-live-trans.md) · [Số đo từng lượt](measurements.csv)

**Kết luận.** Giữ bản thử tách khỏi ứng dụng. Trong tập câu ngắn, gọi DLL giảm trung vị 75,17 ms (26,6%) so với HTTP tắt speculative và 31,32 ms (13,1%) so với HTTP EAGLE 3 v3. Lợi thế tập trung ở giai đoạn trước token đầu. EAGLE vẫn sinh phần còn lại nhanh hơn. Cần thử hội thoại dài, lịch sử thay đổi và xử lý lần khởi động đầu trước khi đưa vào worker thật.

## Kết quả

Mỗi ô là p50 / p95 theo ms, lấy phần tử thứ ceil(p × n) sau khi sắp tăng. Tính riêng từng cột, không cộng các phân vị.

| Cấu hình | Chữ đầu hiển thị | Xong câu | Xử lý prompt | Sinh tiếp |
|---|---:|---:|---:|---:|
| HTTP, không draft | 126,63 / 155,12 | 282,70 / 329,48 | 124,83 / 146,43 | 152,95 / 198,47 |
| DLL, không draft | 48,68 / 61,81 | 207,53 / 254,25 | 47,80 / 54,34 | 157,09 / 202,84 |
| HTTP, EAGLE 3 v3 | 130,29 / 160,60 | 238,85 / 290,38 | 126,84 / 156,99 | 104,64 / 141,91 |

Đo từ lúc gọi `QwenTranslator.translate_contextual` đến callback đầu có chữ và đến khi nhận bản dịch hoàn chỉnh. Có chuẩn hóa, dựng prompt, stream và kiểm tra đầu ra. Không tính chụp hình, OCR, IPC giữa app và worker, render hay thời gian chơi game. HTTP dùng timings server. DLL đo từ lúc khôi phục trạng thái đến mẫu token đầu, sau đó tính cả callback khi sinh tiếp. Mốc nội bộ hai phía có thể lệch nhau.

- RTX 3050 Laptop 6 GB, 4 luồng CPU, Qwen3.5-4B-Q4_K_M, Vulkan b13024, context yêu cầu 3000, greedy, tắt thinking, không quy tắc riêng, không lịch sử, không tên người nói. EAGLE dùng Live-Trans v3 Q4_K_M với tối đa 2 token nháp. Máy có thay đổi cục bộ ở prompt và xử lý văn bản khi đo. Cả ba cùng dùng checkout đó.
- Mỗi cấu hình mở 3 tiến trình. Mỗi lần làm nóng 3 câu rồi đo 10 câu Nhật và 10 câu Anh độc lập, tổng 60 lượt được tính. Thứ tự theo vòng là HTTP–EAGLE–DLL, DLL–EAGLE–HTTP, HTTP–DLL–EAGLE. Mỗi lượt gọi model một lần, không thử lại bản dịch. Tổng token sinh lần lượt 474, 480, 474 theo thứ tự vòng đầu.
- So SHA-256 của danh sách ID từ `/apply-template` và `/tokenize` với ID do DLL tạo trên toàn bộ 23 đầu vào sau khi đo. Số token và hash trùng nhau. Sau câu đầu mỗi phiên, cả ba tái sử dụng 153 token. DLL chỉ lưu trạng thái system khi toàn bộ ID tiền tố trùng khớp. Không có cache bản dịch.
- So với HTTP thường, DLL khác câu số 3 (đánh số từ 0), “Ngày mai tôi sẽ đến trường” và “Ngày mai tôi sẽ đi học”. EAGLE khác câu 10 và 21. Cả ba dịch 田中 thành “Trung”, sai tên Tanaka. Đối chiếu này chưa chứng minh chất lượng tương đương trên hội thoại thật.
- Với HTTP thường, trung vị tổng thời gian trừ prompt và sinh tiếp là 1,99 ms. Gọi /health qua kết nối đang mở mất 0,22 ms. Đo riêng 20 câu cho thấy trung vị mã hóa JSON 0,03 ms, gửi 0,12 ms, đợi header 9,13 ms, đọc dòng 269,77 ms và giải mã JSON 0,18 ms. Hai khoảng chờ gồm cả thời gian server chạy model. Không tách được hàng đợi bên trong server. Không thể quy toàn bộ 75 ms tiết kiệm cho HTTP.

## Khởi động và vòng đời

| Cấu hình | Mở model từng phiên (ms) | Câu đầu sau mở (ms) | p95 sau làm nóng từng phiên (ms) |
|---|---|---|---|
| HTTP | 6368 / 2836 / 3083 | 529 / 444 / 529 | 342 / 316 / 329 |
| DLL | 2714 / 2227 / 2172 | **26936** / 667 / 673 | **426** / 249 / 249 |
| EAGLE | 4054 / 3560 / 3968 | 687 / 524 / 615 | 281 / 295 / 263 |

Câu đầu DLL lần đầu mất 26,38 giây trước chữ đầu. Ngay trong 20 câu đo của phiên này có hai lượt 426 và 475 ms. p95 vượt ngưỡng hồi quy 10% so với HTTP cùng vòng. Hai vòng đo lại không tái hiện. Chưa xác định nguyên nhân và chưa xóa cache driver để thử khởi động mới hoàn toàn. Không bật mặc định.

Cả 9 phiên đều hủy ở callback đầu, từ chối câu giới hạn một token và dịch lại thành công. HTTP kết nối lại sau khi đóng socket. DLL mở lại model ba lần trong cùng tiến trình, RAM RSS và VRAM toàn GPU lần lượt 33/601 MiB ban đầu, 2951/4366 khi nạp, 171/617 sau mỗi lần đóng. Chưa thử giết worker đột ngột, hủy trong lúc prefill, chạy lâu hay cập nhật lịch sử. Chưa triển khai draft trực tiếp, CUDA, Vision, Vision Fast hoặc sampling khác greedy. CT2 không dùng llama.cpp.

## Chạy lại

Từ thư mục gốc với PowerShell, Python 3.12, VS 2022 Build Tools x64, runtime và hai model như trên. Script tải [header b13024](https://github.com/ggml-org/llama.cpp/blob/b13024/include/llama.h) và tạo thư viện import từ DLL cục bộ. Adapter kiểm tra hash llama.dll. Các file sinh ra nằm trong outputs/native7. Chạy không kèm tùy chọn Python -O để giữ kiểm tra assert.

```powershell
$env:PYTHONUTF8 = '1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File benchmarks/qwen_native/build.ps1
if ($LASTEXITCODE) { throw "Build failed" }
$trial = 0
foreach ($order in "http eagle native", "native eagle http", "http native eagle") {
    $trial++
    foreach ($mode in $order.Split(" ")) {
        py -3.12 benchmarks/qwen_native/run.py $mode $trial
        if ($LASTEXITCODE) { throw "Failed $mode $trial" }
    }
}
py -3.12 benchmarks/qwen_native/report.py
# Cần psutil và nvidia-smi cho bước phụ này
py -3.12 benchmarks/qwen_native/probes.py
```
