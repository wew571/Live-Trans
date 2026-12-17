# P7 · So sánh ba phiên bản MangaLens

Đo ngày 17/12/2026 trên Windows. Dùng ba bản core từ Git, trước đợt 1 b7a7342, sau đợt 1 e40365e, sau đợt 2 89bb211. Không trộn thay đổi chưa commit vào các phép đo. Cùng model và runtime cục bộ. Giữa hai đợt còn có 9634216 bổ sung bản dịch tạm cho nhiều widget, nên thay đổi thời điểm phát bản tạm không thể quy hết cho cache.

## Kết luận

Giữ các tối ưu đã tích hợp. Lợi ích rõ nhất là chuyển ảnh trên CPU, Flash Full HD khi hạn chế CPU và định vị Text Hook trên ảnh lặp. Không có bằng chứng tăng tốc đồng đều cho mọi engine. Ưu tiên điều tra riêng lỗi Q5 Fast trả rỗng trên ảnh lớn và kiểm tra gameplay trước khi kết luận cho máy khác.

47 nhóm đo. Trong 21 cấu hình dịch, 292/292 lượt được giữ lại có kết quả cuối giống nhau giữa ba phiên bản, tính cả khởi động và câu lặp. 250 lượt nóng. Một lượt Q5 Fast cùng rỗng. Có lần poll đọc lại phụ đề trước khi bản mới sẵn sàng ở cả ba mốc trong bài HTTP lặp, mỗi mốc một lần, đã ghi riêng và tiếp tục chờ đúng nguồn. Chưa xác nhận có hiện tượng hiển thị sai trong game.

| Đo lại, 30 lượt nóng mỗi mốc | Trước p50 / p95 | Đợt 1 | Đợt 2 |
|---|---:|---:|---:|
| Flash Full HD, 2 luồng CPU | 1.051 / 1.484 | 577 / 707 | 565 / 681 |
| Qwen Full HD, HTTP | 419 / 493 | 418 / 475 | 429 / 506 |

Đã đo lại do p95 Flash 2 luồng tăng 10,9% giữa hai đợt và Qwen HTTP tăng 9,7% p50, 14,5% p95 so với trước đợt 1 trong lô nhỏ. Sau khi đảo thứ tự, Flash giảm 46,2% p50 so với mốc đầu. Qwen HTTP vẫn chậm hơn 2,5% p50 và 2,6% p95, trong ngân sách xem xét 5% và 10%. Không dùng các thay đổi cỡ vài ms làm cam kết hiệu năng.

316 test liên quan qua trên cây làm việc hiện tại, gồm test_live_text_hook, test_live_ocr_flow, test_live_vision_flow, test_live_models và test_live_qwen. Đây là lượt test tập trung, không phải toàn bộ suite ở ba commit.

## Điều kiện và phạm vi

- Một máy i5-12450HX, 12 luồng logic, RAM Windows nhận khoảng 19,8 GiB, RTX 3050 Laptop 6 GiB. Python 3.12.10, OpenCV 4.10.0, NumPy 2.3.5, ONNX Runtime 1.26.0. OCR dùng CPU. Runtime hiện tại liệt kê CPU và Azure, chưa kiểm thử OCR DirectML hay CUDA. cpu2 và cpu4 giới hạn affinity của tiến trình và worker, đặt CUDA_VISIBLE_DEVICES=-1. Đây là mô phỏng hạn chế tài nguyên, chưa thay thế máy khác.
- default chạy mã Git không kèm DLL tùy chọn. native dùng cùng DLL OCR gate và cầu nối Qwen v4 có sẵn trên máy cho cả ba mốc. Cấu hình này kiểm tra khả năng dùng DLL hiện có. Không biên dịch lại DLL từ các mốc cũ. Qwen 4B Vulkan Q4_K_M, yêu cầu EAGLE3 v3 cho văn bản, context 3000, nhiệt độ 0, lịch sử 0. Flash dùng CT2 pivot, mặc định tự chọn thiết bị, chưa ghi trực tiếp thiết bị CT2. Vision context 2500, Q4_K_M hoặc UD-Q5_K_XL, không draft. Không thêm quy tắc.
- [Thời gian](data/timing.csv) dùng ms, p50 và p95 là phần tử thứ ceil(p × N) tính từ 1. Khi N=10, p95 chính là giá trị lớn nhất. Đo theo từng bản, cùng đầu vào, không đồng thời. Nhiệt độ máy, tải nền và cache hệ điều hành có thể ảnh hưởng, nhất là khi khởi động. [Bộ nhớ](data/memory.csv) đo RSS cộng cha và các tiến trình con sau mẫu 2 và mẫu cuối, có thể đếm trùng. GPU là toàn thiết bị qua nvidia-smi. first_total là lượt đầu từng kịch bản, các chế độ Hook cùng engine chia sẻ worker. first50/95 là thời gian đến bản tạm đầu, không phải token nội bộ.
- [Đối chiếu](data/parity.csv) gồm cả lượt khởi động. [Ví dụ](data/examples.csv) lưu đầu ra cuối của bộ câu dựng. Mỗi bộ dịch có 12 cặp Nhật/Anh tính cả 2 lượt đầu làm nóng. Đối chiếu đầu ra giữa phiên bản trên cùng cấu hình. Không quy đồng đầu ra giữa model hay thiết bị. Chưa có chấm nghĩa độc lập của người dịch.
- Chưa đo gameplay, gắn Frida, FPS, thời gian vẽ, cài mới, máy AMD, GPU tích hợp, VRAM thấp hay chạy nhiều giờ. Không dùng số đo từng bước để cộng thành một độ trễ chung.

## Capture, từ điển và nhận diện

| p50 (ms) | Trước | Đợt 1 | Đợt 2 |
|---|---:|---:|---:|
| BGRA → BGR 720p | 4,25 | 0,75 | 0,70 |
| 1080p | 9,54 | 2,03 | 1,65 |
| 1440p | 16,92 | 3,56 | 2,75 |
| 4K | 38,86 | 7,03 | 6,56 |
| Tra cứu 500 mục và một thuật ngữ đích | 0,225 | 0,008 | 0,006 |
| ONNX Tiny | 70,72 | 66,28 | 68,53 |
| ONNX Small | 206,92 | 212,01 | 201,29 |
| ONNX Medium | 965,11 | 933,94 | 881,96 |

Capture dùng _MssCapture với vùng ảnh không liền mạch, so từng pixel và kiểm tra không chia sẻ bộ nhớ. Từ điển dùng một truy vấn lặp trên bộ sinh cố định, không đại diện cho mọi loại dữ liệu. Cả hai làm nóng 3 lượt và đo 30. Các mốc sau đợt 1 dùng cùng mã capture và từ điển. Dao động giữa hai mốc không phải lợi ích riêng của đợt 2. ONNX chạy 2 lượt làm nóng rồi đo 32 ảnh Stella cho từng cặp Det/Rec cùng cỡ. Khớp 492 + 470 + 427 = 1.389 vùng về chữ, polygon và điểm số, so bằng SHA-256 trên đầu ra từng ảnh.

## Định vị Text Hook

Dùng 12 ảnh Stella đầu theo tên, làm nóng từng ảnh để lấy tối đa 6 dòng và 2 nhãn đích. Mỗi ảnh lặp 3 lần. Trong lượt động chỉ đổi một pixel góc ảnh, không đại diện chuyển động toàn cảnh. Mỗi lần cấp một ảnh rồi không cấp thêm trong vòng chờ. Đo từ trước polling đến kết quả định vị, có Tiny Det, Small Rec và IPC thật. Mỗi bên có 159 vị trí khớp cho mỗi bộ.

| 36 lượt | Trước | Đợt 1 | Đợt 2 |
|---|---:|---:|---:|
| Tĩnh, tổng ms | 12.309 | 12.826 | 6.080 |
| Tĩnh, p50 / p95 | 372 / 483 | 381 / 544 | 95 / 370 |
| Tĩnh, lượt Det / Rec | 36 / 36 | 36 / 36 | 12 / 12 |
| Đổi pixel, tổng ms | 9.801 | 10.175 | 6.465 |
| Đổi pixel, p50 / p95 | 284 / 381 | 301 / 400 | 103 / 417 |
| Đổi pixel, lượt Det / Rec | 36 / 36 | 36 / 36 | 36 / 12 |

Đợt 2 giảm tổng thời gian 50,6% và 34,0% so với trước. P95 đổi pixel cao hơn trước 9,5%, lượt phải chạy OCR vẫn có thể chậm. Cache không bỏ qua Detector khi pixel đổi. Chỉ dùng lại Recognition nếu lô vùng OCR vẫn khớp.

## Dịch và chất lượng

- Screen chạy LiveTranslationSession trên khung Full HD dựng, chữ render trước khi tính giờ. Đo từ lần lấy ảnh đầu đến kết quả cuối có chữ nguồn mới, gồm OCR, IPC, dịch, gom dòng, tra từ điển 500 mục. Bỏ qua lần poll còn trả câu trước, đếm ở previous_polls. Kiểm tra mọi câu nguồn OCR trùng câu dựng. Dùng câu liên tiếp khác nhau, không suy ra hành vi khi người chơi gặp lại cùng câu.
- Hook phát sự kiện widget vào vòng dịch thật theo harness phase2a. Vị trí và OCR mô phỏng cố định, mỗi widget phát một cập nhật và ba lần vẽ lại. Bản cũ gọi lại OCR, bản mới trúng cache. Đo từ gửi sự kiện tới poll bản cuối đủ câu. Single là một widget, burst là hai widget cùng luồng, dual là hai luồng. Không cộng kết quả này với thời gian locator.
- Vision đo từ trước detector qua ghép vùng và thêm lề tới bản dịch cuối, ảnh ban đầu 960×160. Riêng Q5 Fast dùng ảnh chữ dựng gấp ba để tái hiện lỗi P5.2. Không so trực tiếp tốc độ Q5 Fast với kích thước ảnh khác.

| Vision, p50 / p95 ms | Trước | Đợt 1 | Đợt 2 |
|---|---:|---:|---:|
| Q4 | 749 / 850 | 757 / 908 | 764 / 897 |
| Q4 Fast | 610 / 631 | 608 / 623 | 612 / 631 |
| Q5 | 839 / 987 | 835 / 944 | 840 / 1.008 |
| Q5 Fast chữ lớn | 835 / 981 | 843 / 987 | 805 / 932 |

Q5 Fast bỏ “There are 13 tickets.” ở cả ba mốc, trong khi “There are 12 tickets.” cho “Có 12 vé.”. Ba cấu hình Vision còn lại phân biệt được 12 và 13. Đây là lỗi tồn tại trước tối ưu, cần kiểm tra riêng. Số đo Q5 Fast tính cả lần trả rỗng, không thể diễn giải thành tốc độ của 10 bản dịch thành công. Bản dịch Text Hook Qwen “電車はまだ来ません。” thành “Chưa đến xe điện rồi.” vẫn thiếu tự nhiên. Mẫu phủ định “Do not go there.”, “行きません。” và cặp số có trong examples.csv. Việc khớp kết quả không chứng minh mọi bản dịch đều đúng.

### Bản dịch cuối, p50 (ms)

| Luồng | Trước | Đợt 1 | Đợt 2 |
|---|---:|---:|---:|
| Full HD Flash, 2 luồng CPU | 982 | 578 | 601 |
| Full HD Flash, 4 luồng CPU | 637 | 397 | 399 |
| Full HD Flash, mặc định không DLL | 265 | 253 | 259 |
| Full HD Flash, có DLL | 238 | 236 | 232 |
| Full HD Qwen, HTTP nội bộ | 396 | 393 | 434 |
| Full HD Qwen, cpp-eagle3 | 282 | 297 | 277 |
| Hook Flash đơn | 146 | 143 | 151 |
| Hook Flash nhiều widget | 139 | 144 | 141 |
| Hook Flash hai luồng | 154 | 147 | 148 |
| Hook Qwen đơn, cpp-eagle3 | 178 | 182 | 181 |
| Hook Qwen nhiều widget, cpp-eagle3 | 316 | 312 | 313 |
| Hook Qwen hai luồng, cpp-eagle3 | 304 | 313 | 312 |

Bản cuối Hook không nhanh hơn đồng đều. Với Qwen nhiều widget, hai mốc đầu không phát bản tạm trong 10 mẫu sau khởi động. Đợt 2 có 10/10 bản tạm, p50 tới chữ đầu 184,6 ms với cpp-eagle3 và 179,6 ms với HTTP. Bản cuối vẫn cần hai lượt dịch cho hai câu. P95 bản cuối nhiều widget cpp-eagle3 còn 560 ms trên bản mới, so với 613 và 661 ms ở hai mốc trước. P95 rất nhạy với một mẫu chậm trong lô nhỏ.

### Bộ nhớ và vòng đời

Trên Full HD Qwen cpp-eagle3, RSS cuối phiên lần lượt 3.811 / 3.810 / 3.831 MiB và VRAM máy 3.925 / 3.936 / 3.942 MiB. Bản mới chạy HTTP khởi động 5.585 ms, cpp-eagle3 4.670 ms ở lần đầu. Không dùng các số đo đơn lẻ này làm cam kết thời gian khởi động.

[Thử tải](data/stress.csv) dùng 10.000 lượt định vị mô phỏng mỗi mốc, ảnh 320×180, hai dòng thay đổi sau mỗi hai lượt, đảo câu đích và kiểm tra vị trí, xóa ngữ cảnh mỗi 1.000 lượt, bỏ chờ polling. Ở phiên bản cuối cache điểm giữ tối đa 256 mục, RSS từ 50,52 lên 50,62 MiB và ổn định từ lượt 3.000. Chưa đủ kết luận về rò bộ nhớ trong game hay model. Đã thử đường dự phòng khi giả lập không có OpenCV ở bước chuyển ảnh, kể cả ảnh 1×1. Đường này không thay thế OpenCV của worker OCR.

## Chạy lại

Tại gốc repo, chạy `pwsh -NoProfile -File benchmarks/phase7/matrix.ps1` trong tiến trình riêng. Cần Python 3.12, font MS Gothic, Git có đủ ba commit, 32 ảnh outputs/stella_*.png của bộ 2A, các model và DLL như trên, models/live-runtime, outputs/phase1/cv410. Công cụ tạo bản trích xuất core trong outputs/phase7 và junction tới model, models, native. Các tệp JSON thô chỉ ở máy đo. Không đổi nhánh hoặc ghi cài đặt người dùng. Tạo lại báo cáo từ JSON bằng `py -3.12 benchmarks/phase7/report.py`.

Các lượt lỗi do thiếu liên kết model và lần đọc lại phụ đề cũ khi hiệu chỉnh bộ đo đã được loại và chạy lại. Khi chạy lại theo script, thứ tự khởi động có thể khác. Mỗi bài đo lặp dùng ba phiên mới, bỏ hai câu đầu mỗi phiên, tổng 30 lượt nóng mỗi mốc trên cùng 10 câu, đảo thứ tự mốc. CSV parity tính thêm hai câu đầu của phiên thứ nhất. So sánh ba mốc theo cùng kịch bản, không đếm các lần lặp là câu mới. Báo cáo không thay mã ứng dụng.
