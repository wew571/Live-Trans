# Đợt 2B · Prototype ngoài ứng dụng

Đối chứng tại a4f1ffd có P6.4 và các thay đổi cục bộ có sẵn trên máy. Toàn bộ thử nghiệm nằm trong tiến trình riêng. Không cài DLL, sửa model, thiết lập lưu hay mã sản phẩm. Mỗi thử nghiệm chạy riêng để tránh quy nhầm lợi ích giữa các bước. Không cộng các tỷ lệ tăng tốc.

Windows, i5-12450HX, Python 3.12, môi trường model và OpenCV theo phase2a/common.py. OCR ép CPU trong tiến trình đo. Cấu hình cpu2 giới hạn affinity trên hai luồng logic của cùng máy. Các kích thước 720p–2160p là ảnh thay đổi kích thước để đo tải. Chưa chạy trên máy AMD, GPU khác, máy ít RAM hoặc game trực tiếp.

## P6.6 · Tái sử dụng phát hiện chữ

Một lô trong một phiên phát lại. So khớp toàn bộ ảnh BGR, phiên worker, model detector và thế hệ capture. Chỉ thử luồng toàn khung, giới hạn 24 MiB pixel, dùng bản sao độc lập như bước grab đã tạo. Trường hợp giữ tham chiếu ảnh trước có thể kéo dài thời gian sống của một khung hình. Thiếu bằng chứng, lỗi hoặc đổi phạm vi thì chạy detector. Vẫn ghép vùng và đánh giá câu hiện tại. Chưa nối vào vòng đời phiên thật.

Tiny Det + Small Rec thật, hai session độc lập đều bật P6.4, dùng chung worker đã làm nóng qua 32 ảnh. Dùng tối đa 6 dòng OCR và hai nhãn làm mục tiêu. Xếp theo tên ảnh, không phải thứ tự gameplay. Đổi thứ tự chạy theo cặp, so cả danh sách hộp và điểm detector, chữ OCR và kết quả định vị. Thời gian locator tính từ ảnh có sẵn đến vị trí, bỏ qua chụp, chờ khung hình, dịch và vẽ.

| Kịch bản | Hit | Tổng locator trước → sau (ms) | p50 trước → sau (ms) |
|---|---:|---:|---:|
| Gốc | 7/32 | 7.745 → 7.225 | 245,7 → 266,0 |
| Lặp mỗi ảnh hai lần | 39/64 | 10.433 → 7.444 | 89,3 → 6,2 |
| Đổi pixel góc ảnh | 0/30 | 4.869 → 4.992 | 90,4 → 94,3 |
| Đo lại gốc hai vòng, đảo thứ tự | 14/64 | 16.429 → 15.249 | 270,6 → 289,2 |
| Mô phỏng dùng kết quả so sánh ở bước chụp | 14/64 | 15.467 → 14.136 | 254,3 → 257,8 |

Bản so lại ảnh tăng p50 định vị 6,9% khi đo lại dù tổng giảm. Không đề xuất bật. Bản dùng bằng chứng so sánh trước giảm tổng 8,6%, p95 từ 410,0 lên 411,8 ms. Bằng chứng phải gắn đúng bản chụp đã phát hiện, không suy ra từ thời gian hoặc kích thước. Trong bài này mô phỏng phép so cuối cùng ngoài thời gian đo cho cả hai nhánh, chưa xác minh được lợi ích qua vòng polling thật.

resolution.py đo riêng detector trên một ảnh Stella ở bốn kích thước. Mỗi ô 2 lượt làm nóng, 12 cặp, p95 là mẫu lớn nhất. Ảnh tĩnh 4K p50 từ 144,6 xuống 8,8 ms, nhưng khi thay ô 16×16 mỗi lượt tăng từ 147,1 lên 153,8 ms. Có ô ảnh động vượt ngân sách 5% p50 hoặc 10% p95, kể cả cấu hình cpu2. Đây là bài stress của bản so lại, không áp dụng cho bản mô phỏng dùng bằng chứng.

## P6.2 · Ghép chữ và kiểm tra vẽ lại

Giữ thuật toán và nhánh xử lý chuỗi rỗng. So khớp trực tiếp khi hai chuỗi giống nhau, LRU 128 chuỗi chuẩn hóa và 256 cặp có thứ tự, bỏ qua lưu đầu vào dài hơn 512 ký tự. Bỏ sớm kiểm tra redraw khi không có mã lượt và không có xuống dòng. Không dùng điểm tương đồng làm điều kiện dùng lại bản dịch. Cache chỉ sống trong một lượt thử. Các patch ở cấp module chỉ phù hợp tiến trình đo riêng, cần thiết kế phạm vi phiên nếu áp dụng.

- 289 cặp đối chiếu gồm dấu câu, chữ đơn, số, phủ định, xuống dòng, chuỗi dài và Unicode lỗi. Khớp điểm gốc. Bài nhãn mới thêm một chữ để vẫn có nhãn ngắn tối đa ba ký tự và chọn đúng cùng lô vùng OCR.
- Phát lại hộp và lô P6.4 từ 32 ảnh. Ép trúng P6.4 bằng cách nạp lại lô tương ứng cho mỗi ảnh, cả hai bên vẫn kiểm tra pixel. Không chạy inference trong thời gian đo. Mỗi bên bỏ 2 lượt rồi đo 20 lượt toàn bộ lô, đổi thứ tự luân phiên, tạo cache mới từng lượt. P50 lô gốc 110,15 → 46,83 ms, lặp 64 ảnh 220,95 → 63,71 ms, đổi nhãn 118,65 → 79,72 ms. Mọi kết quả ghép khớp. Giảm khoảng 1,98 ms/ảnh ở bộ gốc.
- Hook dùng harness 2A với P6.4 bật cả hai bên, OCR và sự kiện giả lập, model dịch thật. Flash CT2 pivot và Qwen 4B Q4_K_M Vulkan EAGLE3 v3, context 3000, nhiệt độ 0, không lịch sử hoặc quy tắc bổ sung. Mỗi cấu hình bỏ 2 cặp đầu, 10 cặp Anh/Nhật lặp 4 lần, cân bằng thứ tự. Từ gửi sự kiện đến poll bản cuối. 240/240 cặp khớp nguồn, bản dịch, vị trí và thứ tự. 320 lần gọi dịch mỗi bên, không retry, Qwen phát bản tạm 120/120 mỗi bên. Số 12/13 và phủ định giữ nguyên trong bài đơn. Qwen vẫn dịch “電車はまだ来ません。” thành “Chưa đến xe điện rồi.” như đối chứng.

| Luồng | p50 trước → sau (ms) | p95 trước → sau (ms) |
|---|---:|---:|
| Flash đơn | 124,2 → 123,7 | 157,5 → 159,2 |
| Flash nhiều widget | 127,9 → 128,1 | 164,6 → 160,9 |
| Flash hai luồng | 129,0 → 129,5 | 169,0 → 165,0 |
| Qwen đơn | 189,0 → 191,5 | 222,8 → 220,8 |
| Qwen nhiều widget | 309,2 → 310,3 | 347,7 → 346,0 |
| Qwen hai luồng | 304,1 → 306,6 | 342,2 → 342,0 |

Không có cải thiện rõ về độ trễ dịch toàn luồng. Chỉ nên cân nhắc với nhiều vùng chữ.

## P5.2 · PNG theo diện tích

Giả thuyết đặt trước là ảnh từ 65.536 pixel trở lên dùng mặc định OpenCV, ảnh nhỏ vẫn dùng mức 1. Không thay đổi kích thước, nội dung hay quy tắc dịch trong codec. Chỉ can thiệp đúng lệnh nén PNG mức 1. Nhánh PIL không thay đổi. Trong dữ liệu Vision, nhãn default của harness 2A chỉ bản **thích ứng**, base là mức 1 hiện tại.

Đo từ tạo bộ nhớ liên tục đến PNG, Base64 và JSON rút gọn trên 32 ảnh Stella, tất cả giải mã khớp từng pixel. Mỗi nhóm làm nóng 3 cặp và đo mỗi ảnh/vùng một lần, đổi thứ tự theo cặp. Nhóm regions dùng mọi vùng hội thoại ghép từ detector và thêm lề như 2A, chưa lọc theo việc có thực sự gửi model. 29/344 vùng đạt ngưỡng. Trên CPU mặc định, p50 đóng gói 0,527 → 0,521 ms, p95 16,44 → 9,10 ms, tổng 650,88 → 459,06 ms. Với 32 vùng 960×160 p50 từ 9,08 xuống 5,15 ms, toàn màn hình 137,14 xuống 76,70 ms. Đây là chi phí đóng gói riêng.

Đo model bằng bộ 12 câu Nhật/Anh của 2A dựng ở kích thước gấp ba trước khi tính giờ để tạo vùng chữ lớn. Cùng ảnh hai nhánh. Chạy Vision và Fast Qwen 4B Q4_K_M và UD-Q5_K_XL, Vulkan, context 2500, nhiệt độ 0, không lịch sử hoặc quy tắc thêm. Mỗi cấu hình chạy AB rồi BA bằng worker mới. Mỗi phiên bỏ 2 câu làm nóng và đo 10 câu tiếp. Total tính từ trước detect đến kết quả cuối, first tới bản tạm đầu. vision_cold.csv ghi riêng lượt đầu và bộ nhớ sau câu thứ hai, RSS có thể đếm trùng và VRAM là toàn GPU. Các chỉ số ms dùng phần tử thứ ceil(p × N), tính từ 1, không nội suy.

| Vision chữ lớn | p50 trước → sau (ms) | p95 trước → sau (ms) |
|---|---:|---:|
| Q4 | 1.022,6 → 1.009,7 | 1.209,0 → 1.215,1 |
| Q4 Fast | 846,9 → 846,0 | 990,6 → 986,5 |
| Q5 | 1.122,3 → 1.133,2 | 1.443,6 → 1.457,8 |
| Q5 Fast | 864,1 → 854,9 | 976,7 → 939,5 |

96 cặp cùng kích thước và kết quả, gồm 80 cặp sau làm nóng. 192 yêu cầu, một POST mỗi yêu cầu. Tất cả ảnh chữ lớn đều đổi cấu hình nén, p50 dung lượng PNG sau làm nóng 50.377 → 96.965 byte. Không thấy lợi ích nhất quán ở tổng thời gian. **Hai cặp cùng rỗng** tại Q5 Fast với “There are 13 tickets.” cả hai lần, chỉ 18/20 lượt nóng mỗi bên có bản tạm. Ba cấu hình khác giữ được 12/13 trong ví dụ này. Kết quả tương đương không chứng minh chất lượng tuyệt đối. Chưa có đánh giá độc lập của người dịch.

## Chạy lại từ thư mục gốc

Cần môi trường như phase2a, ảnh outputs/stella_*.png, font MS Gothic, model OCR và model Qwen đã cài. Dữ liệu mới ghi vào outputs/phase2b, chỉ CSV tổng hợp được lưu trong data. Chạy lần lượt, không đặt biến môi trường trong app.

~~~powershell
py -3.12 benchmarks/phase2b/detect.py default
py -3.12 benchmarks/phase2b/detect.py recheck
py -3.12 benchmarks/phase2b/resolution.py default
pwsh -NoProfile -Command '(Get-Process -Id $PID).ProcessorAffinity=3; py -3.12 benchmarks/phase2b/resolution.py cpu2'
py -3.12 benchmarks/phase2b/detect.py capture
py -3.12 benchmarks/phase2b/matching.py
py -3.12 benchmarks/phase2b/hook.py
py -3.12 benchmarks/phase2b/packing.py default
py -3.12 benchmarks/phase2b/vision_trial.py
py -3.12 benchmarks/phase2b/verify.py
py -3.12 benchmarks/phase2b/verify.py --trial
pwsh -NoProfile -Command '(Get-Process -Id $PID).ProcessorAffinity=3; py -3.12 benchmarks/phase2b/packing.py cpu2'
~~~

Giới hạn hai luồng CPU cho 344 vùng ảnh có tổng đóng gói 651,61 → 458,19 ms, p95 16,24 → 9,30 ms. 267 test liên quan qua trên mỗi nhánh verify. Chỉ nhánh --trial bật P6.2 và P5.2 trong tiến trình pytest. P6.6 kiểm tra riêng bằng detect.py và resolution.py. Không chạy toàn bộ suite trong đợt thử này.

## Đề xuất

Giữ cả ba ngoài ứng dụng. P6.6 dùng kết quả so sánh từ capture là ứng viên ưu tiên đo tiếp trên game thật có cảnh tĩnh và chuyển động. Cần kiểm tra vòng đời khi đổi cửa sổ, hủy và worker khởi động lại trước khi tích hợp. P6.2 chỉ tiết kiệm khoảng 2 ms/ảnh gốc, P5.2 có lợi khi đóng gói vùng lớn nhưng chưa cho thấy hiệu quả dịch ổn định. Kiểm tra riêng Q5 Fast với câu chứa số ở ảnh lớn.
