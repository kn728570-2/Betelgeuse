#include "os_compat.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cstdlib>
#include <filesystem>
#include <system_error>

namespace glimmer_os {

size_t page_size() {
    SYSTEM_INFO si {};
    GetSystemInfo(&si);
    return size_t(si.dwPageSize);
}

int drop_pages(void * addr, size_t bytes) {
    MEMORY_BASIC_INFORMATION mbi {};
    if (!VirtualQuery(addr, &mbi, sizeof(mbi))) return -1;
    // Private pages: the contents are not needed, so do not write them to the page file.
    if (mbi.Type == MEM_PRIVATE && !VirtualAlloc(addr, bytes, MEM_RESET, PAGE_READWRITE)) return -1;
    // VirtualUnlock on pages that are not locked removes them from the working set. It then reports ERROR_NOT_LOCKED, which is expected.
    if (!VirtualUnlock(addr, bytes) && GetLastError() != ERROR_NOT_LOCKED) return -1;
    return 0;
}

long long mem_available_kib() {
    MEMORYSTATUSEX ms {};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return -1;
    return (long long) (ms.ullAvailPhys / 1024);
}

int64_t file_size(const std::string & path) {
    std::error_code ec;
    const auto n = std::filesystem::file_size(std::filesystem::path(path), ec);
    return ec ? -1 : int64_t(n);
}

void setenv_default(const char * name, const char * value) {
    if (!std::getenv(name)) _putenv_s(name, value);
}

}
