# Build bộ cài Windows x64

Máy build cần Git, [Inno Setup 6](https://jrsoftware.org/isdl.php), Rust hỗ trợ edition 2024 với target `x86_64-pc-windows-msvc` và MSVC Build Tools. Script biên dịch DLL kiểm tra vùng OCR từ commit được chọn và kiểm tra ABI trước khi đóng gói. Máy người dùng chỉ cần bộ cài. Khi thiếu DLL hoặc sai ABI, ứng dụng tự dùng NumPy.

Chạy từ thư mục repo:

```powershell
.\installer\build.ps1 -Version 0.1.0 -Ref HEAD -Iscc 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'
```

`-Ref` chọn commit hoặc tag để đưa vào bộ cài. Script xuất mã đã commit bằng `git archive`, tải bản CPython 3.12 x64 từ [Python Standalone Builds](https://github.com/astral-sh/python-build-standalone/releases/tag/20261026) và kiểm SHA-256 trước khi biên dịch. Thư mục `outputs/release` nhận `Live-Trans-Setup-v0.1.0-win-x64.exe` cùng tệp `.sha256`.

Trước khi phát hành, cài trên Windows sạch với tài khoản thường, mở shortcut, chạy **Cài nhanh Flash** và dịch thử Nhật → Việt. Cài đè cùng thư mục để kiểm tra model và cấu hình còn dùng được. Khi gỡ app, Inno Setup giữ các tệp model và cấu hình do app tạo trong thư mục cài đặt.

Chọn đúng commit đã build khi tạo tag GitHub, rồi đính kèm `.exe` và `.exe.sha256` vào release.

## Cập nhật trong ứng dụng

Bản cài có mục tự động kiểm tra và tải trong **Cài đặt**, mặc định bật. Ứng dụng kiểm tra GitHub Releases khi mở, tối đa một lần mỗi 24 giờ, và có nút **Kiểm tra ngay**. Sau khi tải và kiểm SHA-256, ứng dụng chờ người dùng bấm **Thoát và cập nhật** để mở Setup tại thư mục đang cài.

Giữ tag theo dạng `v<version>`, khớp với `-Version` lúc build, và đính kèm đúng cặp tệp `Live-Trans-Setup-v<version>-win-x64.exe` và `.exe.sha256`. Người dùng bản 0.1.3 trở về trước cần chạy bộ cài có tính năng này một lần để nhận các bản cập nhật tiếp theo trong ứng dụng.
