"""Control and inspect how much of a file sits in the Linux page cache.

evict_file() drops one file's clean pages from the page cache. It needs no
root and does not touch other users' cached data, which matters on a shared
lab machine. drop_all_caches() is the classic global method and needs sudo.

resident_fraction() uses mincore(2) to report how much of the file is cached,
so every run can record that it really started cold.
"""

import ctypes
import ctypes.util
import os
import subprocess

_libc = None


def _get_libc():
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        _libc.mmap.restype = ctypes.c_void_p
        _libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                               ctypes.c_int, ctypes.c_int, ctypes.c_long]
        _libc.munmap.restype = ctypes.c_int
        _libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        _libc.mincore.restype = ctypes.c_int
        _libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    return _libc


def resident_fraction(path):
    """Fraction (0.0 to 1.0) of the file's pages that are in the page cache.

    Returns None if mincore is not available. Mapping the file this way does
    not read it, so the measurement itself does not change the cache.
    """
    size = os.path.getsize(path)
    if size == 0:
        return 0.0
    page = os.sysconf("SC_PAGE_SIZE")
    n_pages = (size + page - 1) // page
    libc = _get_libc()
    PROT_READ, MAP_SHARED = 0x1, 0x01
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        if addr is None or addr == ctypes.c_void_p(-1).value:
            return None
        try:
            vec = (ctypes.c_ubyte * n_pages)()
            if libc.mincore(addr, size, vec) != 0:
                return None
            raw = bytes(vec)
            # Only the lowest bit of each byte is defined: 1 = page is cached.
            resident = raw.translate(bytes(b & 1 for b in range(256))).count(1)
            return resident / float(n_pages)
        finally:
            libc.munmap(addr, size)
    finally:
        os.close(fd)


def evict_file(path):
    """Drop this file's clean pages from the page cache (no root needed)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            os.fsync(fd)  # write back any dirty pages first, e.g. right after a download
        except OSError:
            pass
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def drop_all_caches():
    """Global drop of all clean caches. Needs passwordless sudo; affects other users."""
    subprocess.run(["sync"], check=True)
    subprocess.run(["sudo", "-n", "tee", "/proc/sys/vm/drop_caches"],
                   input=b"3\n", stdout=subprocess.DEVNULL, check=True)


def make_cold(path, method="file"):
    """Make the model file cold before a run. Returns the cached fraction afterwards."""
    if method == "global":
        drop_all_caches()
    elif method == "file":
        evict_file(path)
    elif method != "none":
        raise ValueError("unknown page cache method: %r" % method)
    try:
        return resident_fraction(path)
    except OSError:
        return None
