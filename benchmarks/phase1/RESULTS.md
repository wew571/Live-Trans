# Live Trans · Quyết định sau thử nghiệm đợt 1

Đây là số đo bản thử trước tích hợp. Xem [báo cáo sau tích hợp](INTEGRATION.md) để đánh giá bản hiện tại.

Ngày 16/12/2026 trên Windows 11 Home x64, i5-12450HX, RTX 3050 Laptop 6 GiB, Python 3.12.10, NumPy 2.3.5, ONNX Runtime 1.26.0. Đối chứng và bản thử dùng cùng cây làm việc tại b7a7342, gồm các chỉnh sửa dịch và chuẩn hóa có sẵn chưa commit. Graphify ở 9885073f cũ hơn HEAD nên đã đối chiếu trực tiếp với mã đang chạy. Xem [phương pháp và cách chạy lại](README.md).

## Ưu tiên P0 để tiết kiệm CPU

Khi máy cần chia CPU cho cả capture và dịch, giảm thời gian sao chép mỗi khung có thể giúp worker có thêm thời gian chạy. Khi GPU đảm nhiệm dịch, kết quả phụ thuộc vào cấu hình và tải. Không có phương án thắng mọi luồng.

Đối chứng → P0 và P4. Số liệu thời gian trong bảng là p50 / p95 theo ms. Cột CPU là CPU-ms trung bình của riêng tiến trình chính mỗi lượt, gồm cả các khung lặp, không phải phần trăm CPU hệ thống. Mỗi ô 40 lượt sau làm nóng. Replay dùng OpenCV 4.10.0.84, OCR Small det và rec trên CPU, Rust OCR Gate hoạt động.

| Cấu hình | Luồng | Kích thước | Đối chứng | Bản thử | CPU-ms |
|---|---|---|---:|---:|---:|
| Mặc định 12 luồng OpenCV | Flash CUDA | 1280×240 | 181,3 / 213,1 | 175,7 / 203,3 | 25 → 17 |
| Mặc định | Flash CUDA | 1920×1080 | 285,5 / 333,8 | 291,2 / 333,0 | 232 → 259 |
| Mặc định | Qwen Vulkan | 1280×240 | 252,3 / 294,1 | 256,6 / 313,2 | 39 → 30 |
| Mặc định | Qwen Vulkan | 1920×1080 | 365,9 / 424,4 | 341,3 / 419,9 | 323 → 352 |
| OpenCV 1 luồng | Flash CUDA | 1280×240 | 168,6 / 206,6 | 171,1 / 230,3 | 26 → 10 |
| OpenCV 1 luồng | Flash CUDA | 1920×1080 | 282,2 / 350,8 | 294,9 / 337,7 | 236 → 108 |
| OpenCV 1 luồng | Qwen Vulkan | 1280×240 | 246,9 / 301,0 | 244,8 / 296,8 | 39 → 14 |
| OpenCV 1 luồng | Qwen Vulkan | 1920×1080 | 357,3 / 436,2 | 350,6 / 418,7 | 310 → 117 |
| OpenCV 1 luồng, 2 CPU logic | Flash CPU | 1280×240 | 340,7 / 397,1 | 326,7 / 396,7 | 43 → 13 |
| OpenCV 1 luồng, 2 CPU logic | Flash CPU | 1920×1080 | 1.118,5 / 1.410,0 | 583,3 / 653,4 | 721 → 148 |

Flash dùng Mitsua → VinAI với tiếng Nhật, VinAI với tiếng Anh. Cả hai model xác nhận CUDA float16 hoặc CPU int8_float32 theo từng nhóm. Qwen 4B Q4_K_M chạy cpp-eagle3, yêu cầu v3 và Vulkan. Đổi số luồng chỉ áp dụng cho OpenCV của tiến trình chính trong phép đo. Không nên đặt số luồng OpenCV toàn ứng dụng nếu chưa cô lập tác động tới tác vụ khác.

- Với hai CPU logic 0 và 1, hai lượt đảo thứ tự đều cải thiện rõ ở Full HD. Riêng thời gian gọi dịch qua client giảm từ 760,4 xuống 257,4 ms p50. Khả năng giảm tranh chấp CPU khi tiếp tục nhận frame trong lúc dịch phù hợp với số đo. Không thể diễn giải thành tốc độ model tăng ba lần. Replay cấp frame liên tục, trong khi cửa sổ tĩnh có thể ngừng cấp frame.
- Với Flash CUDA Full HD một luồng, trước OCR giảm từ 37,5 xuống 30,3 ms nhưng OCR gồm IPC tăng từ 137,5 lên 152,8 ms và dịch tăng từ 98,2 lên 102,5 ms. Trung vị tổng tăng 4,5%. P95 tổng giảm. Không nên hứa giảm độ trễ ở cấu hình này.
- Với Qwen Full HD một luồng, chữ đầu đến sau 248,8 / 301,5 → 241,6 / 273,6 ms. P95 chữ đầu vùng nhỏ tăng từ 155,7 lên 182,8 ms ở vòng 3–4, vượt 10%. Mẫu chậm nhất 307,1 ms có 19,5 ms trước OCR, 71,6 ms OCR và khoảng 216 ms còn lại đến chữ đầu. Với Flash CUDA vùng nhỏ, p95 tổng tăng 11,5%. Lượt tại p95 có 82,4 ms OCR và 124,5 ms dịch. Chưa xác định nguyên nhân chính xác.

### Đo lại vùng 1280×240

Giữ nguyên cấu hình một luồng và đảo thứ tự thêm hai phiên mỗi bên. Riêng vòng 7–8, p95 tổng Flash là 208,5 → 214,1 ms và p95 chữ đầu Qwen là 194,6 → 172,6 ms. Mức tăng trên 10% không tái hiện. Gộp 80 lượt mỗi bên từ vòng 3–4 và 7–8 như sau.

| Chỉ số | Đối chứng p50 / p95 | Bản thử p50 / p95 |
|---|---:|---:|
| Flash tổng | 171,8 / 208,5 | 171,0 / 222,2 |
| Qwen chữ đầu | 138,3 / 175,2 | 141,3 / 182,4 |
| Qwen tổng | 246,4 / 320,8 | 248,8 / 298,3 |

P95 tổng Flash vẫn cao hơn 6,6%, chữ đầu Qwen cao hơn 4,1%. Chưa có bằng chứng cải thiện ổn định về độ trễ vùng thoại nhỏ. Lợi ích rõ hơn là CPU-ms trung bình của tiến trình chính giảm từ 26,4 xuống 10,9 với Flash và 37,1 xuống 15,0 với Qwen.

## P0, P2 và P4 đo riêng

Các số sau là p50 theo ms, 30 lượt mỗi bên, dùng OpenCV 4.10. Xem [số đo theo từng hàm](data/kernels.csv) để có p95 và đối chiếu OpenCV 4.13.

| Tác vụ | Hiện tại | Thử nghiệm |
|---|---:|---:|
| BGRA → BGR 1280×240, một luồng | 1,219 | 0,055 |
| BGRA → BGR Full HD, một luồng | 9,178 | 1,425 |
| BGRA → BGR 4K, một luồng | 37,113 | 5,936 |
| Ba crop 1280×180, bốn luồng | 3,076 | 0,436 |
| 500 thuật ngữ chung đầu, không khớp | 5,802 | 0,111 |
| 2.000 thuật ngữ đa dạng, không khớp | 0,630 | 0,020 |
| 2.000 thuật ngữ chung đầu, không khớp | 23,203 | 0,186 |
| 2.000 thuật ngữ chung đầu, câu chứa cả đầu lẫn đuôi | 22,871 | 23,507 |
| 2.000 thuật ngữ chung đầu và một tên bị lỗi OCR tìm thấy | 3,107 | 2,463 |
| 10.000 thuật ngữ chung đầu, không khớp | 116,293 | 0,548 |
| Hậu xử lý 5 / 50 / 300 contour | 0,63 / 3,80 / 20,98 | 0,50 / 2,31 / 12,67 |
| Hậu xử lý cả lô 32 ảnh Stella | 49,57 | 34,68 |

**P2 nên cân nhắc khi từ điển lớn.** Với 10.000 mục, lần tra đầu kèm lập chỉ mục tốn 6,0–7,6 ms. Trường hợp nhiều ứng viên chung cả đầu và đuôi vẫn có thể phải quét toàn bộ. Đo lại trên 4.13 cho kết quả tương tự, 22,54 → 23,25 ms. Tra chính xác trên nhóm 2.000 tên chung đầu tăng từ 0,007 lên 0,013 ms. Bản thử ban đầu xử lý chỉ mục trước khi biết có cần khớp gần đúng, tốn 0,23 ms trên ca này. Chuyển sang lọc khi cần đã giảm chi phí đó. Các trường hợp trống và tiếng Anh có thêm chi phí gọi hàm dưới 0,001 ms ở p50. Cần đánh giá phân bố tên thật của người dùng trước khi áp dụng.

**P3 chưa cần Rust.** Phần lớn ca không khớp đã đủ nhanh sau P2. Trường hợp khó còn lại do điều kiện lọc giữ quá nhiều ứng viên trong dữ liệu dựng. Không có số đo Rust và chưa có căn cứ để tăng chi phí đóng gói.

**P4 có ích khi nhiều chữ.** Với 32 ảnh có sẵn, tổng thời gian xử lý polygon giảm 30%, tương đương khoảng 0,47 ms mỗi ảnh nếu chia đều chênh lệch hai trung vị lô. Trong replay câu đơn, mức tiết kiệm thường chỉ khoảng 0,1–0,2 ms. Chưa đáng thêm C++.

## Kiểm chứng và giới hạn

- 480 cặp lượt sau làm nóng qua worker thật, đầu ra OCR và bản dịch theo thứ tự trùng nhau cho từng cặp. Mỗi lượt một yêu cầu OCR và một yêu cầu dịch. Không đánh giá chất lượng ngữ nghĩa. Bỏ lần chạy thăm dò lỗi khởi động tiến trình con Qwen, chỉ dùng các phiên hoàn chỉnh sau khi sửa entry point.
- Mỗi phiên bản OpenCV khớp 727 polygon tổng hợp, 4.100 phép đối chiếu từ điển gồm 563 lần có kết quả, kể cả sửa từ điển, biến thể, danh xưng và thuật ngữ mơ hồ. Thêm 470 polygon trên 32 ảnh game ở 4.10 khớp tọa độ, thứ tự và điểm. 101 test hiện có của capture, từ điển, OCR và luồng OCR qua trên cây làm việc. Các test này kiểm tra ứng dụng gốc, các phép đối chiếu trong benchmark kiểm tra bản thử.
- Chưa chạy trực tiếp khi chơi game, chưa đo FPS game hay render, chưa thử máy AMD, Windows 10, CPU cũ hoặc GPU khác. Hai CPU logic cùng máy không đại diện cho một máy yếu cụ thể. Chỉ kiểm tra ba crop ở bước chuyển ảnh. Chưa đo phiên đa vùng hoàn chỉnh, Vision, Text Hook, NLLB, hay các cấu hình không nêu trên.
- Không đổi mã ứng dụng, model, cấu hình người dùng hay installer. Các phép đo không cho phép tách riêng đóng góp của P0 và P4 lên tổng độ trễ. Nếu chọn tích hợp, nên thử P0 riêng với giới hạn luồng phù hợp, rồi cân nhắc P2 và P4 theo nhu cầu. P5–P6 nằm ngoài đợt này.

Dữ liệu chia theo [mặc định](data/replay-default.csv), [một luồng](data/replay-single.csv), [CPU giới hạn](data/replay-cpu.csv), [lần đo lại](data/replay-repeat.csv) và [gộp vùng nhỏ](data/replay-small-all.csv). Các tệp resources cùng tên lưu từng lần khởi động, bộ nhớ và phân vị từng phiên.
