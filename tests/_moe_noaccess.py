"""Child process for the no-touch test. Prints OK if moe_grouped at batch 1
reads only the selected experts. Any read of a PAGE_NOACCESS page kills the
process with an access violation."""
import ctypes
import sys
from ctypes import wintypes
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import little_gemm as ig  # noqa: E402

PAGE = 4096
MEM_COMMIT_RESERVE = 0x3000
PAGE_READWRITE, PAGE_NOACCESS = 0x04, 0x01
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
k32.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD)]


def paged_copy(arr: np.ndarray, selected: set[int]) -> np.ndarray:
    """Copy [E, ...] so that each expert starts on its own page, then protect
    the unselected experts. Expert stride is padded to whole pages, so this
    only works when the stride is a page multiple (checked by the caller)."""
    e = arr.shape[0]
    per = arr[0].nbytes
    assert per % PAGE == 0, per
    base = k32.VirtualAlloc(None, arr.nbytes, MEM_COMMIT_RESERVE, PAGE_READWRITE)
    assert base
    buf = (ctypes.c_char * arr.nbytes).from_address(base)
    out = np.frombuffer(buf, dtype=arr.dtype).reshape(arr.shape)
    out[...] = arr
    old = wintypes.DWORD()
    for i in range(e):
        if i not in selected:
            assert k32.VirtualProtect(base + i * per, per, PAGE_NOACCESS, ctypes.byref(old))
    return out


def main(fmt: int) -> None:
    rng = np.random.default_rng(7)
    e, f, h = 8, 1024, 1024
    wg = (rng.standard_normal((e, f, h)) * 0.2).astype(np.float32)
    wu = (rng.standard_normal((e, f, h)) * 0.2).astype(np.float32)
    wd = (rng.standard_normal((e, h, f)) * 0.2).astype(np.float32)
    packed = ig.moe_pack(fmt, wg, wu, wd)
    selected = {2, 5}
    for key in ("g", "u", "d"):
        for name in (key, key + "_s"):
            if packed[name] is not None:
                packed[name] = paged_copy(packed[name], selected)
    x = rng.standard_normal((1, h), dtype=np.float32)
    idx = np.array([[2, 5]], dtype=np.int32)
    y = ig.moe_grouped(packed, x, idx, None, f, threads=1)
    assert np.isfinite(y).all()
    y4 = ig.moe_grouped(packed, x, idx, None, f, threads=4)
    assert np.array_equal(y, y4)
    print("OK")


if __name__ == "__main__":
    main(int(sys.argv[1]))
