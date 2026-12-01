// SPDX-License-Identifier: GPL-3.0-only
// Built together with the pinned LunaTranslator attach function by prepare_bundle.py.

#include <windows.h>

#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <string>

int dllinjectwmain(int argc, wchar_t *argv[]);

int wmain(int argc, wchar_t *argv[])
{
    if (argc != 3)
        return EXIT_FAILURE;

    const DWORD pid = std::wcstoul(argv[1], nullptr, 10);
    const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (process == nullptr)
        return EXIT_FAILURE;

    wchar_t game[32768];
    DWORD gameLength = ARRAYSIZE(game);
    wchar_t self[32768];
    const DWORD selfLength = GetModuleFileNameW(nullptr, self, ARRAYSIZE(self));
    if (!QueryFullProcessImageNameW(process, 0, game, &gameLength) ||
        CompareStringOrdinal(game, -1, argv[2], -1, TRUE) != CSTR_EQUAL ||
        selfLength == 0 || selfLength == ARRAYSIZE(self))
    {
        CloseHandle(process);
        return EXIT_FAILURE;
    }

#ifdef _WIN64
    const auto hookName = L"LunaHook64.dll";
#else
    const auto hookName = L"LunaHook32.dll";
#endif
    const auto appPath = std::filesystem::path(self).parent_path();
    auto hook = (appPath / L"LunaHook" / hookName).wstring();
    wchar_t *args[] = {argv[0], argv[1], hook.data()};
    const int result = dllinjectwmain(ARRAYSIZE(args), args);
    CloseHandle(process);
    return result == 1 ? EXIT_SUCCESS : EXIT_FAILURE;
}
