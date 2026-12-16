# Đợt 1 · Đo sau tích hợp P0, P2 và P4

Bản thử ban đầu và cách đọc chỉ số ở [README](README.md). Kết quả dưới đây đo mã ứng dụng, không dùng các hàm thử để thay cho mã mới. Máy Windows 11 x64, i5-12450HX, RTX 3050 Laptop 6 GiB, Python 3.12.10, NumPy 2.3.5, ONNX Runtime 1.26.0. Đối chứng và bản tích hợp dùng chung các thay đổi dịch cục bộ có sẵn ngoài commit.

## P0 · Chuyển buffer ảnh

[Đo riêng](data/p0.csv) trên OpenCV 4.10, 12 luồng mặc định, cho p50 Full HD 9,14 → 1,54 ms, 4K 37,00 → 6,30 ms, ba vùng nhỏ 2,97 → 0,51 ms. Với 4.13, Full HD 8,96 → 1,57 ms. Bản tích hợp xử lý mỗi lần tối đa khoảng 65.536 pixel theo từng dải hàng, không đổi số luồng toàn tiến trình. Cửa sổ game cắt vùng trước khi chuyển. Thiếu OpenCV hoặc gặp lỗi cvtColor thì dùng NumPy.

[Replay P0](data/replay-p0.csv), 40 mẫu mỗi bên. Thời gian theo p50 / p95 tính bằng ms. Cột CPU là trung bình CPU-ms của tiến trình chính.

| Luồng | Đối chứng | P0 | CPU trước → sau |
|---|---:|---:|---:|
| Flash vùng nhỏ | 172,4 / 199,7 | 172,1 / 207,7 | 21,1 → 10,2 |
| Flash Full HD | 277,9 / 326,0 | 268,0 / 325,3 | 219,1 → 98,4 |
| Qwen vùng nhỏ | 236,1 / 281,5 | 243,8 / 287,7 | 34,8 → 15,2 |
| Qwen Full HD | 341,8 / 398,0 | 331,5 / 405,3 | 284,4 → 126,2 |

Trên Full HD, Qwen có chữ đầu sau 232,3 / 296,4 → 219,9 / 285,6 ms. P95 tổng của Qwen lại tăng 1,8%. Lợi ích nhất quán là giảm thời gian CPU của tiến trình chính, không đồng nghĩa tăng FPS game.

## P2 · Tra thuật ngữ trong hội thoại

[Đo riêng](data/p2.csv) với 2.000 tên cùng tiền tố, tra câu không khớp 24,17 → 0,15 ms. Nếu câu chứa cả đầu và đuôi chung, hầu hết ứng viên vẫn được giữ, 22,08 → 22,60 ms. Một lỗi nhận dạng khớp tên thật trong nhóm này mất 3,14 → 2,50 ms. Với 10.000 tên, lần tra đầu kèm xây chỉ mục mất 17,6–18,8 ms. Không lập chỉ mục cho dưới 32 ứng viên hoặc nếu chưa cần xét khớp gần đúng. Giữ đầy đủ danh sách kiểm tra mơ hồ. Đối chiếu 4.100 trường hợp khớp bản quét, 563 lượt có kết quả.

[Đợt đầu](data/replay-p2.csv) với 40 lượt mỗi bên cho p50 tổng Flash tăng 4,7%, Qwen tăng 4,9%. [Đo lại](data/replay-p2-repeat.csv) có p95 tổng Qwen tăng 16,9% và p95 chữ đầu tăng 14,4%, trái chiều vòng đầu. Lượt chậm nhất có 324,5 ms trong yêu cầu dịch trên tổng 394,2 ms. Phần thời gian ngoài trước OCR, OCR và yêu cầu dịch có p95 1,67 → 1,62 ms. Chưa xác định nguyên nhân dao động. Không quy toàn bộ chênh lệch cho chỉ mục.

[Gộp 80 lượt mỗi bên](data/replay-p2-all.csv) cho vùng 1280×240. Flash 165,1 / 217,5 → 171,1 / 209,1 ms, Qwen 243,2 / 285,8 → 246,3 / 292,6 ms, chữ đầu Qwen 129,8 / 181,4 → 129,7 / 183,6 ms. Lợi ích khi tra nhiều tên chưa làm giảm ổn định độ trễ dịch trên bộ câu này.

## P4 · Hậu xử lý vùng chữ

[Đo riêng](data/p4.csv) trên OpenCV 4.10, thời gian p50 cho 5, 50 và 300 contour lần lượt 0,68 → 0,56 ms, 4,39 → 2,61 ms và 23,13 → 14,54 ms. Trên lô 32 ảnh Stella, phần xử lý polygon giảm từ 50,78 xuống 35,14 ms trên 4.10 và từ 67,68 xuống 47,11 ms trên 4.13. Mỗi phiên bản giữ nguyên thứ tự, tọa độ và điểm của 727 polygon dựng và 470 polygon từ ảnh game.

[Replay P4](data/replay-p4.csv), 40 lượt mỗi bên. Chỉ riêng thao tác xử lý polygon tiết kiệm khoảng 0,11–0,15 ms mỗi câu ở trung vị. Không đủ để kết luận dịch nhanh hơn trong toàn luồng. P95 tổng giảm trên cả bốn tổ hợp ở vòng này.

| Luồng | Trước P4, p50 / p95 ms | Sau P4, p50 / p95 ms |
|---|---:|---:|
| Flash vùng nhỏ | 161,3 / 217,9 | 165,7 / 200,5 |
| Flash Full HD | 260,8 / 300,1 | 257,2 / 297,8 |
| Qwen vùng nhỏ | 231,6 / 379,4 | 235,3 / 313,1 |
| Qwen Full HD | 323,3 / 385,9 | 327,1 / 370,9 |

### Đối chiếu đầu ra OCR

[Kiểm tra trên 32 ảnh Stella](data/ocr-parity.csv) với OpenCV 4.10 và ONNX Runtime CPU. Chuyển từng ảnh thành BGRA, chạy hai lần qua chuyển ảnh và OnnxOCR.predict, so sánh tuyệt đối văn bản, thứ tự, tọa độ, điểm phát hiện và điểm nhận dạng. Tiny khớp 492 vùng, Small khớp 470, Medium khớp 427, tổng 1.389 vùng. So sánh từng model với chính phiên bản trước tối ưu, không so độ chính xác giữa các model. 470 vùng Small thuộc cùng bộ ảnh đã dùng để đo tốc độ polygon.

## Giới hạn hai CPU logic

[Flash CPU](data/replay-integrated-cpu.csv), 40 lượt mỗi bên. Full HD giảm từ 1.140,6 / 1.342,7 xuống 577,0 / 656,1 ms, CPU-ms trung bình tiến trình chính từ 737,5 xuống 143,0. Vùng nhỏ giảm từ 341,3 / 400,7 xuống 321,1 / 383,8 ms. Hai phiên riêng đều cùng chiều. Mức giảm lớn ở Full HD chỉ áp dụng cho tình huống thử phải nhận ảnh liên tục khi CPU rất hạn chế. Trên cửa sổ tĩnh có thể không có các khung lặp.

Các vòng P0, P2, P4 và CPU tương ứng 160, 160, 160 và 80 cặp lượt nóng. Cả 560 cặp khớp nguồn OCR và bản dịch. Đây là các lần phát lại cùng bộ câu. Không phải 560 câu độc lập, chưa đo game trực tiếp, chưa đo FPS, Vision hay Text Hook qua model thật trong đợt này. Không thêm Rust hoặc C++.

## Phương pháp

- Mỗi vòng dùng 2 phiên mới mỗi bên, chạy ABBA. Mỗi phiên có 23 câu dựng bằng MS Gothic. Tách lượt khởi động và loại hai lượt làm nóng, còn 10 câu Anh và 10 câu Nhật. Tính p50 và p95 theo phần tử ở vị trí ceil(p × N), bắt đầu từ 1. Bản dịch hoàn tất và nguồn OCR phải trùng theo từng cặp, kể cả các lượt khởi động. Mỗi câu có một yêu cầu OCR và một yêu cầu dịch qua client. Không đo số retry nội bộ hay độ đúng ngữ nghĩa.
- LiveTranslationSession nhận buffer BGRA giả lập ở 60 FPS mục tiêu. Thời gian tính từ lúc nhận frame đầu tới poll kết quả, gồm xử lý ảnh, gate Rust, lập lịch, OCR, IPC và dịch. Không gồm lấy texture thật hoặc vẽ overlay. CPU-ms là trung bình thời gian CPU của tiến trình chính qua một lượt, bao gồm các frame lặp. Không phải phần trăm CPU toàn máy.
- OCR Small det/rec chạy CPU, OpenCV 4.10.0.84. Tiến trình chính giữ mặc định 12 luồng. Flash dùng Mitsua → VinAI cho Nhật, VinAI cho Anh, CT2 CUDA float16. Qwen 4B Q4_K_M, Vulkan, EAGLE3 v3, context 3000, nhiệt độ 0, không lịch sử, không quy tắc thêm. Nhóm CPU giới hạn chỉ chạy Flash với CUDA ẩn, xác nhận CT2 CPU int8_float32 và hai CPU logic 0–1. Đây là mô phỏng giới hạn tài nguyên, chưa thử phần cứng AMD, máy đời cũ hay máy khác.
- Đo từng hàm 30 lượt mỗi bên, làm nóng 3 lượt và đảo thứ tự trong từng cặp. Dữ liệu thô nằm ở outputs/phase1. CSV tổng hợp trong data, gồm cả các tệp resources ghi lượt lạnh và bộ nhớ từng phiên. RSS cộng tiến trình có thể đếm trùng, VRAM là toàn GPU.
- Vòng P0 dùng NumPy cũ so với capture_bgr thật. Vòng P2 giữ P0, dùng 500 thuật ngữ chung tiền tố và hai mục Nhật/Anh trong từ điển chỉ ở RAM. Đối chứng tạm nâng ngưỡng tạo chỉ mục trong tiến trình đo để quét như trước. Vòng P4 giữ P0, đối chứng chỉ thay hai hàm xử lý polygon bằng mã cũ trong worker. Vòng CPU so sánh trước và sau cả P0 và P4. Không bật từ điển ngoài vòng P2. Không cộng chênh lệch giữa các vòng.
- Không thay thiết lập người dùng. Nếu không có các ảnh cục bộ outputs/stella_*.png, bỏ --gameplay. Chạy tuần tự trong PowerShell mới, dùng môi trường và bản OpenCV ghim theo [hướng dẫn](README.md). Mỗi lần chạy ghi đè dữ liệu trùng nhãn trong outputs/phase1.

~~~powershell
$env:MANGALENS_OCR_EP = "cpu"
py -3.12 -B benchmarks/phase1/kernels.py --stage p0
py -3.12 -B benchmarks/phase1/kernels.py --stage p0 --installed
$env:PHASE1_STAGE = "p0"
py -3.12 -B -X utf8 benchmarks/phase1/replay.py base11 trial11 trial12 base12
py -3.12 benchmarks/phase1/report.py --stage p0

py -3.12 -B benchmarks/phase1/kernels.py --stage p2
$env:PHASE1_STAGE = "p2"
$env:PHASE1_SMALL = "1"
py -3.12 -B -X utf8 benchmarks/phase1/replay.py base21 trial21 trial22 base22 base23 trial23 trial24 base24
py -3.12 benchmarks/phase1/report.py --stage p2 --repeat

py -3.12 -B benchmarks/phase1/kernels.py --stage p4 --gameplay
py -3.12 -B benchmarks/phase1/kernels.py --stage p4 --installed --gameplay
py -3.12 -B benchmarks/phase1/verify_ocr.py
$env:PHASE1_STAGE = "p4"
$env:PHASE1_SMALL = "0"
py -3.12 -B -X utf8 benchmarks/phase1/replay.py base41 trial41 trial42 base42
$env:PHASE1_STAGE = "all"
$env:PHASE1_CPU_ONLY = "1"
py -3.12 -B -X utf8 benchmarks/phase1/replay.py base51 trial51 trial52 base52
py -3.12 benchmarks/phase1/report.py --stage p4 --cpu
~~~
