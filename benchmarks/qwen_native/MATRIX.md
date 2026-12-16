# Qwen 4B, Vision và CTranslate2 trên Windows · 16/12/2026

Đo qua LiveModelClient trên RTX 3050 Laptop 6 GB. Mỗi cặp số là p50 / p95 theo ms, xếp tăng và lấy phần tử thứ ceil(p × n). Đo từ khi gửi yêu cầu đến callback chữ đầu và khi nhận câu cuối. Bao gồm IPC, không tính chụp màn hình, OCR và render. Bỏ hai yêu cầu đầu mỗi phiên, đo nóng. Dùng cùng checkout có thay đổi cục bộ về prompt và chuẩn hóa. Không sửa cấu hình lưu của người dùng.

## Qwen văn bản

Vulkan b13024, context 2500, nhiệt độ 0, không lịch sử, không thêm quy tắc. Mỗi cấu hình chạy 15 câu Nhật/Anh, tính 13 lượt, mỗi lượt một yêu cầu dịch. Đối chứng HTTP cùng model nháp. V1 đề xuất tối đa 1 token, v2/v3 tối đa 2. Bảng dùng vòng đo lại theo thứ tự đảo ngược giữa hai đường chạy. Thời gian mở tính đến kết quả đầu tiên.

| Model và draft | Mở trước → sau (s) | Chữ đầu HTTP | Chữ đầu DLL | Xong HTTP | Xong DLL |
|---|---:|---:|---:|---:|---:|
| Q4 v1 | 4,34 → 3,72 | 122/144 | 51/53 | 255/294 | 165/212 |
| Q4 v2 | 4,52 → 3,51 | 124/143 | 52/56 | 228/286 | 157/191 |
| Q5 v1 | 5,01 → 3,90 | 126/135 | 54/58 | 277/325 | 205/236 |
| Q5 v2 | 5,56 → 3,93 | 137/185 | 55/62 | 255/324 | 168/240 |
| Q5 v3 | 5,17 → 3,85 | 137/149 | 54/56 | 245/324 | 162/232 |
| Q5 không draft | 4,17 → 3,40 | 128/144 | 53/59 | 303/392 | 231/305 |

Q5 trùng kết quả HTTP trên bộ này. Q4 v1 và v2 có một câu bỏ mất từ “tàu” trong “Lại trễ tàu rồi”. Lượt thử ban đầu có ngoại lệ Q5 v3 mất 607 ms và Q5 không draft mất 9,90 giây đến câu đầu. Hai lần đo lại Q5 v3 có p95 229 và 232 ms. Chưa xác định nguyên nhân ngoại lệ. Tách riêng thử nghiệm 3 lượt có lịch sử, nhiệt độ 0,7 cho mỗi cấu hình Q5. Cả bốn giữ được phủ định trong câu cuối nhưng đại từ khác nhau.

## Vision và Vision Fast

Dùng llama-server C++ với microbatch Vulkan 128 thay vì 512, giữ nguyên PNG, giới hạn token ảnh và schema JSON. Không đưa ảnh qua DLL văn bản. Projector BF16, cùng cấu hình greedy, 8 ảnh tiếng Anh 960 × 160, tính 6 lượt. Cột VRAM là toàn GPU tại thời điểm sau câu đầu. Chênh lệch nhỏ, chưa đủ để kết luận tăng tốc ổn định.

| Chế độ | GPU trước → sau (MiB) | Chữ đầu trước → sau | Xong trước → sau |
|---|---:|---:|---:|
| Q4 Vision | 4470 → 4411 | 736/806 → 732/749 | 901/987 → 875/941 |
| Q4 Fast | 4469 → 4410 | 567/584 → 562/581 | 727/769 → 718/769 |
| Q5 Vision | 4956 → 4897 | 824/942 → 822/898 | 1054/1094 → 1039/1124 |
| Q5 Fast | 4956 → 4896 | 554/589 → 554/585 | 727/814 → 735/821 |

Các kết quả sau làm nóng trùng đối chứng. Chưa đo ảnh tiếng Nhật, gameplay hoặc CUDA cho Vision. Fast không cung cấp bản chép nguồn thực.

## Mitsua và VinAI

Giữ CTranslate2 4.8.5 CUDA FP16, beam 1. Gộp chuỗi trùng hoàn toàn trong từng lần gọi mỗi model rồi trả về đúng thứ tự. Không dùng cache giữa lượt. Giữ tối thiểu hai dòng khi gộp lô vì thử gộp còn một dòng đã làm Mitsua thêm “for you”. Có thể tắt bằng biến môi trường LIVE_CT2_COMPACT=0.

- 38 lô hỗn hợp 8 dòng gồm một cặp Anh/Nhật lặp 4 lần. P50/p95 từ 102,1/132,3 xuống 99,2/116,7 ms.
- 44 lô 4 dòng khác nhau. P50/p95 từ 104,8/127,6 thành 107,9/127,4 ms. Không có lợi ích cho câu đơn hoặc lô không trùng. Hai vòng đảo thứ tự cho kết quả văn bản trùng nhau. Không suy rộng sang mọi lô.
- Thử INT8 kết hợp FP16 cho một dòng làm trung vị Mitsua tăng từ 27 lên 53 ms, VinAI từ 67 lên 94 ms. Giữ nguyên FP16.

## Chạy lại

Build theo [hướng dẫn](../../native/qwen/README.md), cần nvidia-smi. Tệp JSON từng lượt nằm trong outputs/native7. Có thể thêm tên cấu hình sau nhãn để đo riêng, ví dụ 5v2, 5none, vision, fast, 5vision, 5fast, pivot hoặc pivot_unique.

```powershell
py -3.12 -X utf8 benchmarks/qwen_native/matrix.py before
py -3.12 -X utf8 benchmarks/qwen_native/matrix.py after
```
