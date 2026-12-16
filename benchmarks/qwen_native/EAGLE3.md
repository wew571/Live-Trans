# DLL + EAGLE 3 v3 · 16/12/2026

[Đo câu ngắn](combined.csv) · [Đo câu dài](long.csv) · [Thử nghiệm DLL ban đầu](README.md)

Bản thử chạy trong tiến trình riêng, chưa thay đổi app. Đo từ lúc gọi translate_contextual đến khi có chữ đầu và khi dịch xong, gồm stream và kiểm tra đầu ra. Không gồm chụp hình, OCR, IPC với UI hay render.

## Câu ngắn

Mỗi ô là p50 / p95 theo ms. Lấy phần tử thứ ceil(p × n) trong dãy tăng dần. Mỗi cấu hình có 3 phiên, mỗi phiên bỏ 3 câu làm nóng rồi đo 10 câu Nhật và 10 câu Anh. Cùng 20 câu được lặp lại, tổng 60 lượt mỗi cấu hình. Đo lại toàn bộ đối chứng trong cùng đợt.

| Cấu hình | Chữ đầu | Xong câu | Prompt | Sinh tiếp |
|---|---:|---:|---:|---:|
| HTTP | 130,60 / 155,48 | 297,60 / 341,92 | 128,96 / 152,44 | 165,49 / 206,53 |
| HTTP + EAGLE | 133,69 / 180,92 | 241,46 / 285,78 | 131,58 / 150,92 | 107,82 / 146,99 |
| DLL | 52,21 / 58,37 | 222,92 / 269,77 | 51,23 / 55,48 | 169,03 / 217,88 |
| DLL + EAGLE | 53,05 / 65,90 | 161,18 / 197,95 | 52,21 / 56,23 | 107,47 / 143,85 |

- DLL + EAGLE giảm trung vị xong câu 45,8% so với HTTP, 33,2% so với HTTP + EAGLE và 27,7% so với DLL. So với DLL, phần tiết kiệm đến từ sinh tiếp. Qwen nhận 285/354 token nháp (80,5%), phía HTTP nhận 273/354 (77,1%). Tổng token sinh lần lượt 474, 480, 474, 474 theo thứ tự bảng.
- P95 chữ đầu tăng 12,9% so với DLL đơn. P95 từng vòng DLL + EAGLE xấp xỉ 57/66/57 ms, DLL 56/57/58 ms. Vòng 2 câu số 15 mất 65,3 ms xử lý prompt. Câu số 6 mất 87–98 ms đến chữ đầu trong cả ba vòng dù xử lý prompt chỉ 50–59 ms. Tách biệt token đầu và callback chữ có thể hiển thị. Chưa chấp nhận đánh đổi này cho app.
- DLL + EAGLE mở model trong 2968/2665/2846 ms, câu làm nóng đầu tiên mất thêm 588/547/527 ms. Lần thử kỹ thuật trước đợt đo từng mất 3858 ms cho câu đầu. Không xóa cache driver. Chưa kiểm tra máy cài mới.
- So với HTTP thường, DLL + EAGLE trùng đầu ra 60/60, DLL đơn khác câu số 3, HTTP + EAGLE khác số 10 và 21 (đánh số từ 0, gồm câu làm nóng). Cả bốn vẫn dịch sai tên 田中 thành Trung.

## Câu dài

Một vòng thăm dò với 4 câu Nhật và 4 câu Anh sau 3 câu làm nóng. P95 là giá trị lớn nhất của 8 lượt nên dễ bị ảnh hưởng bởi một lần chậm.

| Cấu hình | Chữ đầu p50 / p95 (ms) | Xong câu p50 / p95 (ms) | Token sinh |
|---|---:|---:|---:|
| HTTP | 156,06 / 160,73 | 868,22 / 1031,79 | 244 |
| HTTP + EAGLE | 154,82 / 174,20 | 587,99 / 716,07 | 244 |
| DLL | 77,09 / 1026,55 | 769,36 / 1837,79 | 244 |
| DLL + EAGLE | 74,73 / 85,63 | 490,75 / 651,90 | 243 |

DLL + EAGLE giảm trung vị 16,5% so với HTTP + EAGLE, nhận 142/202 token nháp. HTTP + EAGLE nhận 137/204. DLL đơn có một lần xử lý prompt mất 1025 ms. Cần thêm mẫu để ước lượng độ ổn định.

Đối chiếu thủ công, DLL + EAGLE khác HTTP thường 3/8 câu. Bản kết hợp giữ đúng hai chiều đổi giờ 3 và 4, phủ định lời hứa và số phòng 307/370. Ba đối chứng đều đảo nghĩa câu hẹn lúc 4 giờ. Bản kết hợp vẫn để sót 田中 và 集合, có lúc dịch Tanaka thành Trung và thêm đại từ. Tập này chưa đủ kết luận chất lượng tương đương.

## Cách chạy và giới hạn

RTX 3050 Laptop 6 GB, Vulkan llama.cpp b13024, Qwen3.5-4B-Q4_K_M, EAGLE 3 Live-Trans v3 Q4_K_M, context 3000, 4 luồng CPU, greedy, tắt thinking, không lịch sử, tên người nói hay quy tắc thêm. Dùng cùng phiên bản prompt tại checkout đang có chỉnh sửa cục bộ. So khớp hash dãy token với HTTP và số token cache (153 sau câu đầu). Mỗi lượt gọi dịch một lần, không thử lại, không tái sử dụng bản dịch.

Bản kết hợp dùng batch 512, ubatch 128, trích đặc trưng ba tầng và lưu trạng thái cả hai model cùng vector biên. Mỗi vòng chỉ phát token do Qwen xác nhận, lùi trạng thái nếu bác dự đoán. Tối đa hai token nháp như server. DLL đơn dùng backend sampling và kích thước batch mặc định như phép đo trước. Timings nội bộ server và DLL có ranh giới khác nhau, ưu tiên so thời gian từ ứng dụng.

Đã thử hủy sau 3 callback, giới hạn 1–4 token, đổi system prompt, khôi phục sau hủy và mở lại model. Hai đợt mở/đóng 3 lần trong cùng tiến trình cho RSS sau đóng 247/271/327 và 193/214/283 MiB. Đợt hai VRAM toàn GPU trước khi chạy 1222 MiB, sau đóng 1281/1237/1244 MiB. RAM tăng lặp lại, chưa đủ chứng minh rò rỉ. Giữ ở mức prototype cho tới khi kiểm tra bộ nhớ dài hạn, hội thoại có lịch sử, hủy trong prefill và worker chết giữa stream. Chưa đo CUDA, Vision hay gameplay.

Chạy từ thư mục gốc với môi trường trong README. Cần build lại vì giao diện DLL đã đổi.

```powershell
$env:PYTHONUTF8 = '1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File benchmarks/qwen_native/build.ps1
if ($LASTEXITCODE) { throw "Build failed" }
$trial = 0
foreach ($order in "combined native eagle http", "http eagle native combined", "native combined http eagle", "native combined eagle http") {
    $trial++
    $label = if ($trial -eq 4) { "long" } else { "v$trial" }
    foreach ($mode in $order.Split(" ")) {
        py -3.12 benchmarks/qwen_native/run.py $mode $label
        if ($LASTEXITCODE) { throw "Failed $mode $label" }
    }
}
py -3.12 benchmarks/qwen_native/report.py --combined
py -3.12 benchmarks/qwen_native/report.py --long
py -3.12 benchmarks/qwen_native/probes.py --combined
```
