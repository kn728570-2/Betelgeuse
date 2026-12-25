#pragma once

// C++ port of the TI-Nspire CX II CAS library addrmath2
// (source-v002/addrmath_definitions.txt and its Python reference port
// addrmath_cli.py, document SHA256
// b9f313fe11907c9ec4ba059157ece1c0fe3bc75750f9ce3fe110ae70c18c346e).
//
// Same names, argument order, inclusive [start,end] ranges and -1 "invalid"
// sentinel as the TI-Basic source. Two deliberate differences, both because
// TI-Basic integers are arbitrary precision and these are int64_t:
//   * alignup/rend/fits/astep return -1 (invalid) where the exact result does
//     not fit in int64_t, instead of a larger integer;
//   * astep keeps the TI definition n*ceiling(x/n) with no guard; n == 0 is
//     undefined there and returns -1 here.
// The TI "list" and "matrix" arguments become range / span-of-ranges.
// Everything here is constexpr and header-only (host code; no CUDA).

#include <cstddef>
#include <cstdint>
#include <limits>

namespace addrmath {

using i64 = int64_t;

struct range { i64 lo; i64 hi; }; // inclusive, like the TI list {lo,hi}

namespace detail {
constexpr i64 i64_max = std::numeric_limits<i64>::max();
// TI ceiling(a/n) and floor(a/n) for a >= 0, n > 0
constexpr i64 ceil_div(i64 a, i64 n) { return a/n + (a%n != 0 ? 1 : 0); }
constexpr i64 floor_div(i64 a, i64 n) { return a/n; }
} // namespace detail

// LibPriv validpair(t): valid inclusive range
constexpr bool validpair(range t) { return !(t.lo < 0 || t.lo > t.hi); }

// LibPriv validmap(rs): every row a valid inclusive range
constexpr bool validmap(const range * rs, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (rs[i].lo < 0 || rs[i].lo > rs[i].hi) return false;
    }
    return true;
}

// LibPub check_overlap(a,b,c,d): -1 invalid, 0 clear, 1 overlap
constexpr int check_overlap(i64 a, i64 b, i64 c, i64 d) {
    if (a > b || c > d || a < 0 || c < 0) return -1;
    if (a <= d && c <= b) return 1;
    return 0;
}

// LibPub batch_check(t,rs): -1 invalid, 0 clear, else first hit (1-based row)
constexpr i64 batch_check(range t, const range * rs, size_t n) {
    if (!validpair(t)) return -1;
    if (!validmap(rs, n)) return -1;
    for (size_t i = 0; i < n; ++i) {
        if (t.lo <= rs[i].hi && rs[i].lo <= t.hi) return i64(i) + 1;
    }
    return 0;
}

// LibPub mapcheck(rs): {-1,-1} invalid, {0,0} clear, {row1,row2} first overlap (1-based)
struct pair { i64 first; i64 second; };
constexpr pair mapcheck(const range * rs, size_t n) {
    if (!validmap(rs, n)) return {-1, -1};
    for (size_t i = 0; i + 1 < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (rs[i].lo <= rs[j].hi && rs[j].lo <= rs[i].hi) return {i64(i) + 1, i64(j) + 1};
        }
    }
    return {0, 0};
}

// LibPub aligned(a,n): -1 invalid, 0 not aligned, 1 aligned
constexpr int aligned(i64 a, i64 n) {
    if (n <= 0 || a < 0) return -1;
    return a%n == 0 ? 1 : 0;
}

// LibPub alignup(a,n): next aligned address including this one; -1 invalid
constexpr i64 alignup(i64 a, i64 n) {
    if (n <= 0 || a < 0) return -1;
    const i64 q = detail::ceil_div(a, n);
    if (q > detail::i64_max/n) return -1; // not representable (TI would return the big integer)
    return n*q;
}

// LibPub aligndown(a,n): previous aligned address including this one; -1 invalid
constexpr i64 aligndown(i64 a, i64 n) {
    if (n <= 0 || a < 0) return -1;
    return n*detail::floor_div(a, n);
}

// LibPub rend(a,n): last inclusive byte of a base+size allocation; -1 invalid
constexpr i64 rend(i64 a, i64 n) {
    if (a < 0 || n <= 0) return -1;
    if (a > detail::i64_max - (n - 1)) return -1; // not representable
    return a + n - 1;
}

// LibPub pages(n,p): page count rounded up; -1 invalid
constexpr i64 pages(i64 n, i64 p) {
    if (n < 0 || p <= 0) return -1;
    return detail::ceil_div(n, p);
}

// LibPub inrange(x,a,b): inclusive membership; -1 invalid, 0 outside, 1 inside
constexpr int inrange(i64 x, i64 a, i64 b) {
    if (a < 0 || a > b) return -1;
    return (a <= x && x <= b) ? 1 : 0;
}

// LibPub fits(a,n,w): base+size fits a w-bit unsigned address space; -1 invalid
constexpr int fits(i64 a, i64 n, i64 w) {
    if (a < 0 || n <= 0 || w < 1 || w > 64) return -1;
    // a, n < 2^63, so a + n < 2^64 is exact in uint64_t
    const uint64_t end = uint64_t(a) + uint64_t(n);
    if (w == 64) return 1;
    return end <= (uint64_t(1) << w) ? 1 : 0;
}

// LibPub astep(x,n) = n*ceiling(x/n) (alignment staircase; unguarded in TI)
constexpr i64 astep(i64 x, i64 n) {
    if (n == 0) return -1;
    // ceiling for any sign, matching the Python reference port
    const i64 q = x/n;
    const i64 c = (x%n != 0 && ((x < 0) == (n < 0))) ? q + 1 : q;
    if (c != 0 && (c > detail::i64_max/(n < 0 ? -n : n))) return -1;
    return n*c;
}

// Self-checks: the README's handheld checks and the reference tests
// (test_addrmath_reference.py), evaluated at compile time.
static_assert(check_overlap(100, 199, 150, 249) == 1, "addrmath check_overlap");
static_assert(check_overlap(100, 199, 200, 299) == 0, "addrmath check_overlap");
static_assert(check_overlap(0, 0, 0, 0) == 1 && check_overlap(0, 0, 1, 1) == 0, "addrmath single byte");
static_assert(check_overlap(5, 4, 0, 3) == -1, "addrmath invalid range");
static_assert(alignup(4100, 4096) == 8192, "addrmath alignup");
static_assert(aligndown(4100, 4096) == 4096 && aligned(8192, 4096) == 1 && aligned(4097, 4096) == 0, "addrmath align");
static_assert(rend(4096, 512) == 4607 && rend(0x80200000, 0x10000) == 0x8020ffff, "addrmath rend");
static_assert(pages(9216, 4096) == 3 && pages(8192, 4096) == 2 && pages(0, 4096) == 0, "addrmath pages");
static_assert(inrange(5, 0, 5) == 1 && inrange(6, 0, 5) == 0 && inrange(1, 3, 2) == -1, "addrmath inrange");
static_assert(fits(i64(1) << 62, i64(1) << 62, 63) == 1 && fits(1, 4, 2) == 0 && fits(0, 4, 2) == 1, "addrmath fits");
static_assert(astep(4100, 4) == 4100 && astep(4101, 4) == 4104, "addrmath astep");

} // namespace addrmath
