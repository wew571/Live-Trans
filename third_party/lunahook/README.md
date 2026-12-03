# LunaHook trong Live Trans

Live Trans dùng `worker.py` để đọc chữ từ cửa sổ game đã chọn. Bundle đi cùng mã nguồn app và chạy trên Windows x64 với game x86 hoặc x64.

## Mã nguồn và giấy phép

Các tệp ZIP bên dưới đi cùng binary và là đầu vào của `prepare_bundle.py`. Script kiểm tra SHA-256 trước khi giải nén hoặc build.

- `LunaTranslator-dade058de61b797f90e97aa03d2a23763d3d5b77.zip` chứa mã nguồn và các script build của LunaTranslator v12.1.4.2. [Mã nguồn upstream](https://github.com/HIllya51/LunaTranslator/tree/dade058de61b797f90e97aa03d2a23763d3d5b77)
- `minhook-b4289327718fb9dacf3294a3739db86527e51913.zip` là mã nguồn MinHook dùng cho hai DLL chạy trong game. [Commit MinHook](https://github.com/TsudaKageyu/minhook/tree/b4289327718fb9dacf3294a3739db86527e51913)
- `uchardet-06029ec3340cdf6bf9a6a537dafb3f39eda0560e.zip` là mã nguồn nhận diện bảng mã dùng cho host. Build áp dụng phần chỉnh sửa uchardet có sẵn trong CMake của LunaTranslator. [Commit uchardet](https://gitlab.freedesktop.org/uchardet/uchardet/-/tree/06029ec3340cdf6bf9a6a537dafb3f39eda0560e)

`worker.py`, `attach_main.cpp` và `prepare_bundle.py` là phần mã nguồn Live Trans dùng để chạy và build các thành phần này, phát hành theo GPLv3. Xem `LICENSES/` để biết giấy phép LunaTranslator và các thông báo bản quyền áp dụng. Khi phân phối binary, giữ kèm các tệp ZIP, các tệp mã nguồn này, tài liệu này và các thông báo giấy phép.

### Thay đổi ngày 2026-12-01

`LunaHost64.dll`, `LunaHook32.dll` và `LunaHook64.dll` được build từ các nguồn đã ghim bên trên. Live Trans dùng smart pointer WRL của Windows SDK cho hai tệp Bakin và Ren’Py vốn dùng ATL. Mã xử lý game còn lại dùng nguồn LunaHook đã ghim. Hai module game được link với runtime MSVC tĩnh.

`BakinClrHelper.dll` và `LunaTmpFontLoader.dll` được build cùng module game x86 từ `BakinClrHelper.cs` và `LunaTmpFontLoader.cs` trong ZIP LunaTranslator. CMake của Luna dùng C# compiler và `mscorlib.dll` đi kèm .NET Framework 4 trên Windows để build hai DLL quản lý.

`LunaAttach32.exe` và `LunaAttach64.exe` được build từ hàm attach của LunaTranslator cùng điểm vào `attach_main.cpp` của Live Trans. Helper xác thực đường dẫn game đã chọn và dùng module đi kèm đúng kiến trúc. Bản Live Trans bỏ phần vá kiểm tra chữ ký của engine Wolf trong hàm upstream.

Host x64 dùng Microsoft Visual C++ Redistributable x64 đã cài trong Windows. Có thể cài runtime từ mục **Quản lý mô hình** của Live Trans. [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)

## Build lại bundle

Dùng Python 3.12, CMake 3.31.8, Visual Studio 2022 Build Tools với bộ C++ x86/x64 **14.44.35207**, Windows SDK **10.0.26100.0** và .NET Framework 4 có `csc.exe` 64-bit. Chạy lệnh sau từ thư mục gốc Live Trans.

```powershell
py -3.12 third_party/lunahook/prepare_bundle.py
```

Chỉ định `--cmake` nếu CMake nằm ngoài `PATH`. Dùng `--output` để ghi các tệp build vào thư mục khác. Quá trình build sử dụng các ZIP trong thư mục này. `native-checksums.sha256` ghi hash của các binary đi kèm, còn lần build mới có thể tạo hash khác do metadata của trình biên dịch.
