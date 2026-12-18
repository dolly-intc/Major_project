"""
Thin Windows API layer for the runtime applier (ctypes, standard library only).

Everything the applier needs from the operating system, in one place:
  - Snapshot              all processes (pid -> parent, image name) from one kernel call; the
                          threads (with creation times) of tracked processes only;
  - ThreadHandles         an open handle per live thread, kept across ticks. Each thread is
                          identified by (pid, tid, creation time), because Windows reuses thread ids;
  - thread cycles         QueryThreadCycleTime: CPU cycles the thread has run, counted at the fixed
                          reference (TSC) rate. This is the operating-system counterpart of VTune's
                          CPU_CLK_UNHALTED.REF_TSC, which Model C's busy-thread count was trained on
                          (busy = >= 0.5 G reference cycles per second);
  - set_qos()             Windows "EcoQoS" (SetThreadInformation + ThreadPowerThrottling), the
                          settled placement mechanism (PROJECT_CONTEXT.md §5);
  - set_cpu_sets()        SetThreadSelectedCpuSets: a soft preference for a set of cores, the
                          stronger option. Unlike a hard affinity mask, it does not stop the
                          kernel from balancing load;
  - thread_role()         a stable name for a kind of thread: the module and offset of the
                          thread's start address, e.g. "zstd.exe+0x1a2b0". Thread ids change
                          between runs; this name does not.
Never SetThreadAffinityMask (README.md in this folder).
"""

import ctypes
import struct
from ctypes import wintypes

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll")

TH32CS_SNAPPROCESS = 0x2
TH32CS_SNAPTHREAD = 0x4
INVALID_HANDLE = ctypes.c_void_p(-1).value

THREAD_SET_INFORMATION = 0x0020
THREAD_QUERY_INFORMATION = 0x0040
THREAD_SET_LIMITED_INFORMATION = 0x0400
THREAD_QUERY_LIMITED_INFORMATION = 0x0800
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010

THREAD_INFO_POWER_THROTTLING = 3          # THREAD_INFORMATION_CLASS.ThreadPowerThrottling
THREAD_POWER_THROTTLING_CURRENT_VERSION = 1
THREAD_POWER_THROTTLING_EXECUTION_SPEED = 0x1
THREAD_QUERY_WIN32_START_ADDRESS = 9      # THREADINFOCLASS.ThreadQuerySetWin32StartAddress
LIST_MODULES_ALL = 3


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]


class THREADENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ThreadID", wintypes.DWORD), ("th32OwnerProcessID", wintypes.DWORD),
                ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG), ("dwFlags", wintypes.DWORD)]


class THREAD_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


class MODULEINFO(ctypes.Structure):
    _fields_ = [("lpBaseOfDll", ctypes.c_void_p), ("SizeOfImage", wintypes.DWORD), ("EntryPoint", ctypes.c_void_p)]


_k = kernel32
_k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_k.Process32FirstW.argtypes = _k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
_k.Thread32First.argtypes = _k.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
_k.OpenThread.restype = _k.OpenProcess.restype = wintypes.HANDLE
_k.OpenThread.argtypes = _k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_k.CloseHandle.argtypes = [wintypes.HANDLE]
_k.QueryThreadCycleTime.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_ulonglong)]
_k.QueryThreadCycleTime.restype = wintypes.BOOL
_k.GetThreadTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(ctypes.c_ulonglong)] * 4
_k.GetThreadTimes.restype = wintypes.BOOL
_k.SetThreadInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
_k.SetThreadInformation.restype = wintypes.BOOL
_k.SetThreadSelectedCpuSets.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.ULONG), wintypes.ULONG]
_k.SetThreadSelectedCpuSets.restype = wintypes.BOOL
_k.GetSystemCpuSetInformation.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG),
                                          wintypes.HANDLE, wintypes.ULONG]
_k.GetSystemCpuSetInformation.restype = wintypes.BOOL
_k.K32EnumProcessModulesEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_void_p), wintypes.DWORD,
                                       ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
_k.K32EnumProcessModulesEx.restype = wintypes.BOOL
_k.K32GetModuleInformation.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.POINTER(MODULEINFO), wintypes.DWORD]
_k.K32GetModuleInformation.restype = wintypes.BOOL
_k.K32GetModuleBaseNameW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPWSTR, wintypes.DWORD]
_k.K32GetModuleBaseNameW.restype = wintypes.DWORD
ntdll.NtQueryInformationThread.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.ULONG,
                                           ctypes.POINTER(wintypes.ULONG)]
ntdll.NtQueryInformationThread.restype = ctypes.c_long


SYSTEM_PROCESS_INFORMATION_CLASS = 5
STATUS_INFO_LENGTH_MISMATCH = 0xC0000004
_SPI_SIZE = 0x100          # SYSTEM_PROCESS_INFORMATION (x64)
_STI_SIZE = 0x50           # SYSTEM_THREAD_INFORMATION (x64)
ntdll.NtQuerySystemInformation.argtypes = [ctypes.c_int, ctypes.c_void_p, wintypes.ULONG,
                                           ctypes.POINTER(wintypes.ULONG)]
ntdll.NtQuerySystemInformation.restype = ctypes.c_long


class Snapshot:
    """All processes and their threads from ONE NtQuerySystemInformation call.

    Why not Toolhelp: on a busy machine (the dev laptop runs ~6,000 threads) walking every
    thread entry through ctypes costs ~60 ms per tick. Here the kernel fills one buffer; process
    entries are read for all processes (cheap, a few hundred), thread entries only for the
    processes being tracked (threads_of). Each thread entry already carries its creation time,
    which tells a reused thread id from the original thread."""

    _buf = None

    def __init__(self):
        size = len(Snapshot._buf) if Snapshot._buf is not None else 1 << 21
        while True:
            if Snapshot._buf is None or len(Snapshot._buf) < size:
                Snapshot._buf = ctypes.create_string_buffer(size)
            need = wintypes.ULONG(0)
            st = ntdll.NtQuerySystemInformation(SYSTEM_PROCESS_INFORMATION_CLASS, Snapshot._buf,
                                                len(Snapshot._buf), ctypes.byref(need))
            if (st & 0xFFFFFFFF) == STATUS_INFO_LENGTH_MISMATCH:
                size = max(need.value + (1 << 16), 2 * len(Snapshot._buf))
                continue
            if st != 0:
                raise OSError(f"NtQuerySystemInformation status 0x{st & 0xFFFFFFFF:08X}")
            break
        mv = memoryview(Snapshot._buf)
        base = ctypes.addressof(Snapshot._buf)
        self._mv, self.procs, self._entry = mv, {}, {}
        off = 0
        while True:
            nxt, nthreads = struct.unpack_from("<II", mv, off)
            name_len, = struct.unpack_from("<H", mv, off + 0x38)
            name_ptr, = struct.unpack_from("<Q", mv, off + 0x40)
            pid, ppid = struct.unpack_from("<QQ", mv, off + 0x50)
            name = ""
            if name_ptr and name_len:
                rel = name_ptr - base
                name = bytes(mv[rel:rel + name_len]).decode("utf-16-le", "replace")
            self.procs[pid] = (ppid, name)
            self._entry[pid] = (off, nthreads)
            if nxt == 0:
                break
            off += nxt

    def threads_of(self, pids) -> dict:
        """{tid: (pid, creation time)} for the threads of the given processes."""
        out, mv = {}, self._mv
        for pid in pids:
            e = self._entry.get(pid)
            if e is None:
                continue
            off, n = e
            t = off + _SPI_SIZE
            for _ in range(n):
                ctime, = struct.unpack_from("<q", mv, t + 0x10)
                tid, = struct.unpack_from("<Q", mv, t + 0x30)
                out[tid] = (pid, ctime)
                t += _STI_SIZE
        return out


def descendants(root_pid: int, procs: dict) -> set:
    """root_pid plus every live process descended from it (e.g. a Python driver -> x264.exe).
    A parent id that Windows has reused is guarded against by requiring the child to be in
    the snapshot with the root (or a descendant) as parent."""
    if root_pid not in procs:
        return set()
    children = {}
    for pid, (ppid, _) in procs.items():
        if pid != ppid:
            children.setdefault(ppid, []).append(pid)
    tree, stack = {root_pid}, [root_pid]
    while stack:
        for c in children.get(stack.pop(), []):
            if c not in tree:
                tree.add(c)
                stack.append(c)
    return tree


class Thread:
    __slots__ = ("pid", "tid", "create_time", "handle", "cycles", "role")

    @property
    def key(self):
        return (self.pid, self.tid, self.create_time)


def _open_thread(tid: int):
    full = (THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION
            | THREAD_SET_LIMITED_INFORMATION)
    h = _k.OpenThread(full, False, tid)
    if not h:
        h = _k.OpenThread(THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION
                          | THREAD_SET_INFORMATION, False, tid)
    return h or None


def thread_cycles(h) -> int:
    v = ctypes.c_ulonglong()
    return v.value if _k.QueryThreadCycleTime(h, ctypes.byref(v)) else -1


class ThreadHandles:
    """Open handles to the threads of tracked processes, kept across ticks.
    sync(pids, threads_snapshot) opens handles for new threads, closes those that ended, and
    notices thread-id reuse (same tid, different creation time = a new thread)."""

    def __init__(self, roles: "RoleNamer" = None):
        self.by_tid = {}
        self.roles = roles

    def sync(self, threads: dict) -> list:
        """threads: {tid: (pid, creation time)} of the tracked processes (Snapshot.threads_of)."""
        for tid in [t for t in self.by_tid if t not in threads]:
            self._close(tid)
        out = []
        for tid, (pid, ctime) in threads.items():
            th = self.by_tid.get(tid)
            if th is not None and (th.pid != pid or th.create_time != ctime):     # thread id reused
                self._close(tid)
                th = None
            if th is None:
                h = _open_thread(tid)
                if h is None:
                    continue
                th = Thread()
                th.pid, th.tid, th.handle, th.create_time = pid, tid, h, ctime
                th.cycles = None
                th.role = self.roles.role(pid, h) if self.roles else None
                self.by_tid[tid] = th
            out.append(th)
        return out

    def _close(self, tid):
        th = self.by_tid.pop(tid, None)
        if th is not None and th.handle:
            _k.CloseHandle(th.handle)
            th.handle = None        # anyone still holding this Thread (the actuator) sees it is gone

    def close_all(self):
        for tid in list(self.by_tid):
            self._close(tid)


# --- actuation -------------------------------------------------------------------------------

def set_qos(h, state: str) -> int:
    """state: 'eco' (EcoQoS on), 'high' (explicitly off), 'default' (let Windows decide).
    Returns 0 on success, else the Windows error code."""
    s = THREAD_POWER_THROTTLING_STATE()
    s.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION
    if state == "eco":
        s.ControlMask = s.StateMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED
    elif state == "high":
        s.ControlMask, s.StateMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0
    else:
        s.ControlMask = s.StateMask = 0
    ok = _k.SetThreadInformation(h, THREAD_INFO_POWER_THROTTLING, ctypes.byref(s), ctypes.sizeof(s))
    return 0 if ok else ctypes.get_last_error()


def set_cpu_sets(h, ids) -> int:
    """Soft core preference; ids=[] clears it. Returns 0 on success, else the Windows error."""
    arr = (wintypes.ULONG * max(1, len(ids)))(*ids)
    ok = _k.SetThreadSelectedCpuSets(h, arr if ids else None, len(ids))
    return 0 if ok else ctypes.get_last_error()


def cpu_set_ids() -> dict:
    """{logical processor index (group 0): CPU set id}. CPU sets are named by ids, not by
    logical processor numbers, so the P/E core lists from topology.py must be translated."""
    n = wintypes.ULONG(0)
    _k.GetSystemCpuSetInformation(None, 0, ctypes.byref(n), None, 0)
    buf = ctypes.create_string_buffer(n.value)
    if not _k.GetSystemCpuSetInformation(buf, n, ctypes.byref(n), None, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    raw, out, off = buf.raw, {}, 0
    while off + 20 <= n.value:
        size = int.from_bytes(raw[off:off + 4], "little")
        set_id = int.from_bytes(raw[off + 8:off + 12], "little")
        group = int.from_bytes(raw[off + 12:off + 14], "little")
        lp = raw[off + 14]
        if group == 0:
            out[lp] = set_id
        off += size or 32
    return out


# --- thread roles ----------------------------------------------------------------------------

class RoleNamer:
    """Names a thread by the module + offset of its start address. Module lists are cached per
    process and refreshed once when an address falls outside every known module (a DLL loaded
    after the first look)."""

    def __init__(self):
        self.modules = {}

    def _load(self, pid):
        mods = []
        hp = _k.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
        if hp:
            try:
                arr = (ctypes.c_void_p * 1024)()
                need = wintypes.DWORD()
                if _k.K32EnumProcessModulesEx(hp, arr, ctypes.sizeof(arr), ctypes.byref(need), LIST_MODULES_ALL):
                    for i in range(min(1024, need.value // ctypes.sizeof(ctypes.c_void_p))):
                        mi = MODULEINFO()
                        name = ctypes.create_unicode_buffer(260)
                        if (_k.K32GetModuleInformation(hp, arr[i], ctypes.byref(mi), ctypes.sizeof(mi))
                                and _k.K32GetModuleBaseNameW(hp, arr[i], name, 260)):
                            mods.append((mi.lpBaseOfDll or 0, mi.SizeOfImage, name.value.lower()))
            finally:
                _k.CloseHandle(hp)
        self.modules[pid] = mods
        return mods

    def role(self, pid: int, h):
        addr = ctypes.c_void_p()
        st = ntdll.NtQueryInformationThread(h, THREAD_QUERY_WIN32_START_ADDRESS, ctypes.byref(addr),
                                            ctypes.sizeof(addr), None)
        if st != 0 or not addr.value:
            return None
        a = addr.value
        for attempt in range(2):
            mods = self.modules.get(pid) if attempt == 0 else self._load(pid)
            if mods is None:
                mods = self._load(pid)
            for base, size, name in mods:
                if base <= a < base + size:
                    return f"{name}+0x{a - base:x}"
        return "unknown"

    def forget(self, pid):
        self.modules.pop(pid, None)
