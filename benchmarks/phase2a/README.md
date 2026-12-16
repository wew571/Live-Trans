# Đợt 2A · Vision và Text Hook

Đo tại 9634216 ngày 16/12/2026. Tất cả mã thử chạy ngoài ứng dụng. Graphify khớp commit khi bắt đầu. Bản đối chứng bao gồm các thay đổi cục bộ có sẵn về prompt, chuẩn hóa và luồng dịch. Không chỉnh ứng dụng, cài đặt, model hoặc bộ cài. Chưa triển khai DLL, Rust hay Vision Native Bridge.

## Khuyến nghị

1. Ưu tiên kiểm chứng tiếp P6.4 với game thật. Tránh nhận dạng lại khi cả lô vùng chữ không đổi có lợi nhất với khung lặp. Cần đo tỷ lệ lặp trong đúng thứ tự thời gian trước khi chọn tích hợp.
2. Giữ 45 ms để gom widget. Hạ còn 30 ms có thể đẩy câu đầu vào model trước khi bản vẽ lại tới.
3. PNG mặc định nhanh hơn mức nén 1 khi đo riêng, nhưng chênh lệch sau cắt vùng quá nhỏ để ưu tiên thay đường truyền ảnh. Chưa có bằng chứng cần thêm C++ hoặc Rust ở các phép đo này.

## P5.0–P5.2 · Vision

Ảnh dựng 960×160, mỗi ảnh có đúng một vùng chữ. Thời gian từ trước detect_text tới kết quả cuối qua LiveModelClient, gồm phát hiện, ghép vùng, thêm lề giống live, IPC và Qwen. So sánh PNG mức 1 với mặc định OpenCV. Mỗi ô là p50 / p95 theo ms, 20 lượt nóng mỗi bên. Cột chữ đầu là callback bản dịch tạm, không phải token đầu nội bộ của model.

| Chế độ | Chữ đầu cũ | Chữ đầu thử | Tổng cũ | Tổng thử |
|---|---:|---:|---:|---:|
| Q4 Vision | 602,0 / 638,5 | 590,0 / 635,9 | 769,9 / 866,4 | 761,3 / 840,3 |
| Q4 Fast | 432,9 / 455,8 | 429,2 / 446,1 | 611,9 / 635,6 | 609,3 / 640,2 |
| Q5 Vision | 645,0 / 709,8 | 646,9 / 722,5 | 844,9 / 967,7 | 844,3 / 994,3 |
| Q5 Fast | 438,5 / 456,3 | 434,5 / 477,5 | 628,8 / 658,6 | 635,1 / 675,8 |

- 80 cặp nóng trùng đầu ra và kích thước. Tính cả khởi động, 192 yêu cầu có đúng một HTTP POST mỗi yêu cầu. Fast trả nhãn giữ chỗ thay cho bản chép nguồn. Các ví dụ 12/13 vé và có/không đi giữ được phân biệt trên bộ này.
- Ảnh thật sự gửi model rộng 154–471 px, cao 58–73 px. PNG p50 từ 0,57–0,58 còn 0,25–0,28 ms. Q4 Vision đối chứng có prompt 210,7 ms và decode 532,5 ms ở trung vị, riêng gửi HTTP khoảng 0,18 ms. Không tách riêng thời gian projector hay token hình ảnh. Cột outside đo chênh thời gian client và hàm dịch trong worker, gồm IPC, lập lịch và ghi log. Không diễn giải số đó thành thời gian IPC thuần.
- P5.1 kiểm tra vùng nhớ bằng shares_memory và đối chiếu từng byte. Khi ảnh đã liên tục, ascontiguousarray ở hai tầng không tạo bản sao thứ hai. Với crop lệch stride chỉ có một bản sao. Bỏ bước gọi phía ngoài đổi 0,0138 thành 0,0135 ms trên crop 960×160. Không có lý do thay resize, lề hoặc giới hạn token ảnh.
- P5.2 đo riêng năm cách nén, tất cả giải mã khớp pixel. Tính cả đóng gói, Base64 và JSON tối giản, PNG mặc định giảm 10,13 → 6,06 ms p50 trên vùng 960×160 lấy từ ảnh Stella. Ảnh nguyên màn hình 1867×1080 hoặc 1936×1100 giảm 146,65 → 81,97 ms. Đây là phép thử tải lớn, không phải độ trễ thông thường của Vision. Ảnh chữ dựng có JSON lớn hơn, 10.917 → 14.329 byte ở trung vị, dù thời gian giảm 2,57 → 0,95 ms.

[Xem dữ liệu Vision](data/vision.csv), [khởi động và bộ nhớ](data/vision_cold.csv), [đóng gói frame](data/packet.csv) và [PNG](data/png.csv).

## P6.0–P6.3 · Text Hook

Dùng vòng dịch LiveTextHookSession và model thật. Nạp sự kiện dựng từ điểm đọc sự kiện đã giải mã JSON. Không gắn Frida vào game. Mỗi widget nhận một cập nhật và ba lần vẽ lại giống nhau. Mô phỏng vị trí cố định cho từng câu để cô lập việc phát bản dịch tạm theo commit 9634216. Từng cặp có session mới cùng một worker đang nóng, đổi thứ tự AB/BA theo câu. Mỗi ô 10 lượt mỗi bên. Với N=10, p95 là mẫu chậm nhất.

| Luồng | Tổng cũ p50 / p95 ms | Tổng thử p50 / p95 ms | Chữ đầu p50 cũ → thử |
|---|---:|---:|---:|
| Flash đơn | 120,2 / 160,8 | 122,0 / 159,8 | Không stream |
| Flash hai widget | 123,5 / 158,8 | 121,3 / 164,3 | Không stream |
| Flash hai luồng | 137,3 / 160,0 | 125,3 / 168,5 | Không stream |
| Qwen đơn | 188,6 / 220,7 | 183,9 / 218,8 | 113,2 → 107,6 |
| Qwen hai widget | 321,6 / 361,8 | 310,0 / 343,8 | 111,9 → 110,6 |
| Qwen hai luồng | 302,2 / 342,8 | 300,0 / 341,2 | 108,5 → 105,1 |

- 60 cặp nóng có cùng nguồn, thứ tự, bản dịch và vị trí. Cả hai bên bỏ qua 300 sự kiện vẽ lại mỗi bên, không giảm số yêu cầu dịch. Mỗi bên có 30 lần gọi Flash theo lô và 50 lần gọi Qwen, không retry. Qwen phát bản tạm ở cả 30/30 lượt nóng mỗi bên. Không thể quy chênh lệch nhỏ từng luồng cho một tối ưu cụ thể. Câu “電車はまだ来ません。” vẫn có bản Qwen chưa tự nhiên ở cả hai bên. Việc trùng kết quả không xác nhận độ đúng ngữ nghĩa.
- P6.1 thử giữ 128 kết quả biến đổi chuỗi mỗi hàm, bỏ qua đầu vào trên 512 ký tự. 512 sự kiện lặp 8 mẫu giảm 9,81 → 4,85 ms, nhưng 512 sự kiện khác nhau tăng 10,22 → 10,70 ms. Chưa nên bật mặc định.
- P6.2 giữ SequenceMatcher, dùng đường nhanh khi hai chuỗi giống hệt, nhớ tối đa 256 điểm so khớp. Loại sớm phép so redraw không có turn ID và không có xuống dòng. Không dùng điểm gần giống để tái sử dụng bản dịch. 144 cặp so khớp mất 4,38 → 3,68 ms với danh sách có khớp chính xác, 4,30 → 3,89 ms khi OCR sai một ký tự.
- P6.3 xử lý 128 cập nhật hai luồng giảm 3,73 → 3,19 ms. Tốc độ sự kiện/s trong CSV là thông lượng xử lý lô trong bộ nhớ, không phải tần suất game. Mô phỏng đồng hồ với redraw sau 35 hoặc 44 ms cho một mục chờ nếu giữ 45 ms và hai mục khi hạ xuống 30 ms với lượt đầu đang chạy. Hai mục chờ chưa chứng minh hai lần gọi model. Không đổi cửa sổ trong phép đo chính.

[Xem replay](data/hook.csv), [vi chuẩn](data/hook_micro.csv) và [ranh giới thời gian](data/queue_boundary.csv).

## P6.4 · Định vị chữ

Dùng 32 ảnh Stella cục bộ với Tiny Det và Small Rec trên CPU. Sau lần đầu, p50 detection 89,1 ms và recognition 157,0 ms. Chạy lại chính logic ghép vùng của session bằng các hộp và chuỗi đã ghi trong RAM, dùng tối đa 6 dòng OCR làm mục tiêu cộng 2 nhãn ngắn. Tổng thời gian cả lô giảm 103,0 → 39,8 ms p50, giữ nguyên kết quả gồm 161 vị trí được ghép. Số này không đo độ chính xác vị trí độc lập, không gồm inference OCR.

Thử riêng việc giữ một lô nhận dạng gần nhất trong cùng worker, tối đa 8 MiB pixel. So sánh chính xác toàn bộ tọa độ, thứ tự và pixel từng crop. Thay một giá trị pixel hoặc đảo thứ tự hộp buộc gọi lại. Không tái sử dụng bản dịch hay bỏ qua detector.

| Phát lại | Lượt tránh gọi Rec | Tổng cũ → thử | p95 cũ → thử |
|---|---:|---:|---:|
| 32 ảnh theo tên file | 7/32 | 5.711 → 4.759 ms | 305,6 → 312,1 ms |
| Mỗi ảnh phát hai lần liên tiếp | 39/64 | 11.338 → 4.627 ms | 304,9 → 243,4 ms |

Ảnh theo tên file có thể trùng, không phải chuỗi thời gian gameplay. P95 nhóm đầu tăng 2,1%. Nếu tích hợp cần quản lý thời hạn giữ ảnh, xóa khi đổi phiên, game, worker hoặc model, tránh ghi kết quả sau hủy và kiểm tra RAM. Bản thử dùng một luồng tuần tự, không áp dụng cơ chế này vào ứng dụng.

[Xem detection và recognition](data/anchor_models.csv), [ghép vùng](data/anchor.csv) và [thử giữ một lô](data/anchor_rec.csv).

## Cách chạy lại

Máy đo Windows 11 x64, i5-12450HX, RTX 3050 Laptop 6 GiB, Python 3.12, OpenCV 4.10 từ thư mục thử đợt 1. Cần các phụ thuộc dự án, Pillow, psutil, pytest, font MS Gothic và model đã cài. Nếu thiếu bản ghim OpenCV ở outputs/phase1/cv410, xem [hướng dẫn đợt 1](../phase1/README.md). Script dùng models/live-runtime trước site-packages. Chạy riêng từng tiến trình từ thư mục gốc. Chỉ các file tổng hợp CSV được lưu trong git. Dữ liệu gốc ở outputs/phase2a, chạy lại sẽ ghi đè các tệp cùng tên.

~~~powershell
py -3.12 -B -X utf8 benchmarks/phase2a/packet.py
py -3.12 -B -X utf8 benchmarks/phase2a/png_bench.py
py -3.12 -B -X utf8 benchmarks/phase2a/vision.py
py -3.12 -B -X utf8 benchmarks/phase2a/hook_micro.py
py -3.12 -B -X utf8 benchmarks/phase2a/anchor_rec.py
py -3.12 -B -X utf8 benchmarks/phase2a/hook_replay.py
py -3.12 -m pytest -q tests/live/test_live_text_hook.py tests/hook/test_text_cleaner.py tests/live/test_live_vision_flow.py tests/translation/test_live_qwen.py
py -3.12 -B -X utf8 benchmarks/phase2a/verify.py
~~~

- Hai lệnh test cuối đều qua 214 test, gồm trường hợp widget ẩn, retry và loại bản tạm cũ. verify.py thay hàm trong bộ nhớ của tiến trình riêng để kiểm tra PNG mặc định và thử nghiệm P6.1–P6.2. Thử rút thời gian chờ và lưu lô Rec được kiểm tra riêng. Không chạy toàn bộ test của ứng dụng trong lần khảo sát này.
- Mọi p50/p95 lấy phần tử thứ ceil(p × N) tính từ 1. Vi chuẩn đổi thứ tự theo cặp, làm nóng ba lượt rồi đo 30 lượt, riêng packet 60 và PNG 32 lượt đổi thứ tự xoay vòng. Giá trị thời gian tính bằng ms, dung lượng PNG và JSON tính bằng byte. Mỗi cặp phải cho cùng đầu ra, bộ nén phải khôi phục đúng từng pixel.
- Vision dùng Qwen 4B Q4_K_M và UD-Q5_K_XL, yêu cầu Vulkan, context 2500, không thinking, không lịch sử hay quy tắc bổ sung, nhiệt độ 0. Mỗi cấu hình hai phiên mỗi bên theo thứ tự ABBA. Mỗi phiên 12 câu, loại hai câu đầu, 5 Nhật và 5 Anh còn lại. Thời gian lạnh từ lần phát hiện đầu đến kết quả đầu, RSS cộng các tiến trình liên quan có thể đếm trùng, VRAM toàn GPU sau câu thứ hai. Không tính capture thật, overlay, cache, Script hay nhiều vùng đồng thời.
- Hook Qwen 4B Q4_K_M, context 3000, yêu cầu Vulkan và EAGLE3 v3, xác nhận cpp-eagle3. Flash dùng pivot Mitsua/VinAI theo cấu hình hiện tại, không thu telemetry thiết bị CT2. Cả hai tắt lịch sử, không thêm quy tắc, Qwen nhiệt độ 0. Mỗi chế độ 12 cặp, bỏ hai cặp đầu, giữ 5 Nhật và 5 Anh. Queue từ trước sự kiện đầu tới lúc vào hàm dịch, first tới poll bản tạm đầu, total tới poll bản cuối có đủ nguồn. Độ phân giải poll khoảng 1 ms. Không đo thời gian gắn hook, game chạy thật, FPS hoặc máy AMD. Các phép đo từng phần không cộng được thành thời gian đầu cuối.
