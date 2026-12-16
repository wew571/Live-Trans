# Đợt 1 · Bộ đo P0–P4

Xem [kết quả và lệnh đo sau tích hợp](INTEGRATION.md). Phần dưới mô tả thí nghiệm ban đầu tại commit 21a2c6c. Để tái lập chính xác bản thử cũ cần dùng mã của commit đó. Các phép đo từ điển và polygon trên mã hiện tại gọi thẳng bản đã tích hợp.

Thư mục này chỉ chứa mã thử nghiệm. Chạy từng script bằng tiến trình Python riêng. Không import replay.py hoặc worker.py vào ứng dụng vì chúng thay hàm trong bộ nhớ tiến trình đo. Không ghi settings, từ điển, model hay bộ cài. Script ghi kết quả vào outputs/phase1 và ghi đè những lượt trùng nhãn.

## Những gì được so sánh

- P0 dùng cvtColor cho ảnh BGRA uint8, giữ cách cắt kênh và sao chép bằng NumPy khi không phù hợp. Ảnh giả lập có stride, ảnh đảo hàng, crop và trường hợp thiếu backend đều được kiểm tra bằng so sánh pixel.
- P1 chạy hai nhánh qua cùng LiveTranslationSession, LiveModelClient và worker thật. Mã đo tách theo từng tiến trình, không bật log ứng dụng. Mỗi frame đi qua phép chuyển ảnh tương ứng, chỉ ghi thời gian chuyển frame đầu của câu. Cả hai nhánh giữ Rust OCR Gate sẵn có khi tải được.
- P2 dùng ba cặp ký tự rời nhau trong mỗi khóa fuzzy dài ít nhất sáu ký tự. Một lần thêm, xóa hoặc thay thế chỉ có thể phá tối đa một cặp. Lọc theo ít nhất hai cặp có mặt, kể cả cặp lặp, rồi giữ thứ tự ban đầu và gọi lại logic gốc với đầy đủ danh sách kiểm tra mơ hồ. Chỉ tạo chỉ mục khi còn đoạn CJK cần xét, làm mới khi snapshot thay đổi. Chỉ đo dialogue(), gồm tùy chọn đưa tên người nói vào thuật ngữ. Không thay speaker(). Adapter này dành cho một luồng đo.
- P3 là bước quyết định có cần Rust sau P2. Không thêm DLL nếu số đo chưa chứng minh lợi ích.
- P4 chỉ thay cách sắp xếp bốn đỉnh và tính giới hạn mask. Giữ OpenCV, Pyclipper, thứ tự, ngưỡng, phép mở rộng và cách tính điểm. So sánh chính xác cả tọa độ và confidence trên từng biến thể. Không thêm C++.
- Replay so với đối chứng dùng đồng thời P0 và P4. P2 được đo riêng để tránh gán nhầm lợi ích cho câu không dùng từ điển. Không cộng kết quả từng hàm thành tốc độ toàn hệ thống.

## Chạy lại trên Windows x64

Dùng Python 3.12 với phụ thuộc ứng dụng, psutil, Pillow, font MS Gothic và môi trường models/live-runtime. Replay đầy đủ cần OCR Small, Mitsua, VinAI và Qwen 4B Q4_K_M EAGLE3 v3, Vulkan, bridge v4, CUDA cho CT2. Chỉ bài đo trên máy này cần các cấu hình trên. Các hàm đề xuất chạy trên CPU. Chạy từ thư mục gốc, trong PowerShell mới. Giữ nguyên thứ tự và không chạy các phép đo cùng lúc.

~~~powershell
py -3.12 -m pip install --no-deps --only-binary=:all: --target outputs/phase1/cv410 opencv-contrib-python==4.10.0.84
$env:MANGALENS_OCR_EP = "cpu"
py -3.12 -B -X utf8 benchmarks/phase1/kernels.py --gameplay
py -3.12 -B -X utf8 benchmarks/phase1/kernels.py --installed
py -3.12 -B -X utf8 benchmarks/phase1/replay.py
$env:PHASE1_THREADS = "1"
py -3.12 -B -X utf8 benchmarks/phase1/replay.py base3 trial3 trial4 base4
$env:PHASE1_CPU_ONLY = "1"
py -3.12 -B -X utf8 benchmarks/phase1/replay.py base5 trial5 trial6 base6
$env:PHASE1_CPU_ONLY = "0"
$env:PHASE1_SMALL = "1"
py -3.12 -B -X utf8 benchmarks/phase1/replay.py base7 trial7 trial8 base8
py -3.12 benchmarks/phase1/report.py --single --cpu --repeat
~~~

Không bật --gameplay nếu không có ảnh Stella trong outputs. Cờ này chỉ dùng ảnh cục bộ stella_*.png để lấy score map từ detector Small rồi đo lại hậu xử lý, không lưu ảnh hoặc nội dung game. Cờ --installed dùng OpenCV có sẵn thay vì bản trong outputs/phase1/cv410. Dùng report.py không có cờ để tổng hợp riêng vòng 1–2. Báo cáo kiểm tra đúng backend của lần đo này và dừng nếu số lượt, số lần gọi hoặc kết quả hai nhánh khác nhau.

## Cách đọc dữ liệu

- kernels.csv dùng mili giây. Mỗi cặp chạy đổi thứ tự, 3 lần làm nóng rồi 30 lần đo mỗi bên. Cột trial_first_ms bao gồm xây chỉ mục khi tra lần đầu, không tính đọc hay biên dịch regex từ điển. Các dòng game_batch tính thời gian cả bộ ảnh. Mốc p50/p95 lấy phần tử thứ ceil(p × N) sau sắp xếp, tính từ 1.
- replay-*.csv dùng 2 phiên mỗi nhánh, đảo thứ tự ABBA. Mỗi phiên có 23 câu, tách lượt khởi động và bỏ thêm 2 lượt làm nóng. Mỗi ô còn 40 mẫu, 20 Nhật và 20 Anh. Replay ở 60 FPS mục tiêu, đổi một ô nền 40×24 sau ảnh đầu. Không dùng lịch sử hay quy tắc thêm, Qwen nhiệt độ 0, context 3000. Mỗi lượt có một yêu cầu OCR và một yêu cầu dịch, không đo riêng retry bên trong model.
- total tính từ lúc nhận buffer BGRA đầu tiên đến khi poll có bản cuối. first là lúc có bản dịch tạm đầu tiên. pre bao gồm chuyển ảnh, so khung, đợi ảnh ổn định và lập lịch trước yêu cầu OCR. det gồm tiền xử lý và detection, post là xử lý polygon, rec_crop gồm cắt, sắp xếp và nhận dạng. ocr và model đo ở client, tính cả IPC. Các khoảng thời gian chồng nhau, không cộng các cột. Không tính lấy texture Windows, chờ trước frame đầu và vẽ overlay.
- parent_cpu là tổng CPU-ms của các luồng tiến trình chính trong lúc chờ một câu, gồm cả các khung chụp lặp và khoảng đợi đến frame đầu. Dùng trung bình vì bộ đếm Windows có bước lớn. Không phải phần trăm CPU toàn máy. resources-*.csv ghi thời gian từ start đến câu đầu, tổng RSS các tiến trình liên quan (có thể đếm trùng trang chia sẻ) và VRAM toàn GPU sau lần làm nóng cuối. Không phải bộ nhớ đỉnh.
- Dữ liệu thô JSON/JSONL nằm trong outputs/phase1. Chỉ CSV tổng hợp được lưu cùng mã thử. Không bật Python -O vì các kiểm tra dùng assert.

Các vòng 1–2 dùng số luồng OpenCV mặc định của tiến trình chính. Vòng 3–4 chỉ cho OpenCV ở tiến trình chính dùng một luồng, không giới hạn số luồng của worker. Vòng 5–6 giữ chế độ một luồng, ẩn GPU CUDA và giới hạn tiến trình đo cùng worker vào hai CPU logic đầu tiên. Chỉ chạy Flash trong vòng này. Vòng 7–8 đo lại riêng vùng nhỏ với cùng cấu hình vòng 3–4, sau đó gộp bốn phiên mỗi bên vào small-all. Mọi giới hạn chỉ có hiệu lực trong tiến trình thử.
