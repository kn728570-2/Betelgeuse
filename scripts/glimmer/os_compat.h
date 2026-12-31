#pragma once
// OS calls used by the Glimmer host code. Linux is inline; Windows is in tools/server/glimmer/glimmer-os-win32.cpp so that <windows.h> stays out of CUDA sources.
#include <cstddef>
#include <cstdint>
#include <string>

namespace glimmer_os {

size_t page_size();
// Release the resident pages in [addr, addr + bytes). Pages of a file mapping load again from the file on next access. Returns 0 on success.
int drop_pages(void * addr, size_t bytes);
// Available physical memory in KiB, or -1 when unknown.
long long mem_available_kib();
// File size in bytes, or -1 when the file does not exist.
int64_t file_size(const std::string & path);
// Set an environment variable only when it is not set.
void setenv_default(const char * name, const char * value);

}

#ifndef _WIN32
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace glimmer_os {

inline size_t page_size() { return size_t(sysconf(_SC_PAGESIZE)); }

inline int drop_pages(void * addr, size_t bytes) { return madvise(addr, bytes, MADV_DONTNEED); }

inline long long mem_available_kib() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[128];
    long long kib = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %lld", &kib) == 1) break;
        kib = -1;
    }
    fclose(f);
    return kib;
}

inline int64_t file_size(const std::string & path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0 ? int64_t(st.st_size) : -1;
}

inline void setenv_default(const char * name, const char * value) { setenv(name, value, 0); }

}
#endif
