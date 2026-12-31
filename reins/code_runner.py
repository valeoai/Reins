"""Run a driver-written Python script inside a confined interpreter: the driver's code tool.

    python -m reins.code_runner SCRIPT.py [ARGS...]

Why it exists: the driver is good at writing code, and most of what it gets wrong is metric
(it reads a distance off a camera and spends the whole of it). A script
can do the arithmetic -- measure pixels, project through the camera model, threshold a depth map --
and hand back a few numbers instead of an image the driver has to eyeball.

What confines it. A benchmark driver must not read the session's privileged files (result.json,
evaluator.log, the recorder log, the config snapshot; prompts/protocol.md). On Linux kernels
>= 5.13, opportunistic Landlock LSM confinement restricts filesystem access at the kernel level
before user code runs; on all kernels, an immutable PEP 578 audit hook closure plus native-module
and OS/signal guards enforce defense-in-depth:

    reads     only under: the frames dir, the code dir, Python lib/site-packages, reins/perception_client.py
    writes    only under: the code dir
    spawn     never (subprocess, os.system, exec*, fork, posix_spawn, pty)
    network   only to the perception service address, if one is configured
    native    ctypes, sqlite3, and carla are forbidden; cv2 readers/writers are guarded

The rules come from environment variables set by reins.mcp_server:
CARLA_PROBE_FRAMES, CARLA_PROBE_CODE_DIR and optionally CARLA_PROBE_PERCEPTION_ADDR (and, for the
post-drive review only, CARLA_PROBE_EXTRA_READ: more read-only directories).

Output is the script's stdout and stderr, truncated to `max_output_chars`, so a script that prints
an image as text cannot blow up the driver's context.
"""
from __future__ import annotations

import errno
import io
import os
import platform
import runpy
import signal
import stat
import sys
import sysconfig
import traceback
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple

MAX_OUTPUT_CHARS = int(os.environ.get("CARLA_PROBE_CODE_MAX_OUTPUT", "6000"))
TIMEOUT_S = int(os.environ.get("CARLA_PROBE_CODE_TIMEOUT_S", "120"))

_SPAWN_EVENTS = frozenset({
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
    "os.forkpty", "pty.spawn", "os.startfile", "_posixsubprocess.fork_exec",
})
# Modules that spawn processes, reach C/libc/RPC directly, or open arbitrary DB files.
_FORBIDDEN_TOP_LEVEL = frozenset({
    "_posixsubprocess", "subprocess", "multiprocessing", "pty",
    "ctypes", "_ctypes", "carla", "libcarla", "sqlite3", "_sqlite3",
})
_FORBIDDEN_IMPORTS = frozenset({
    *_FORBIDDEN_TOP_LEVEL, "ctypes.util",
})
_PATH_READ_EVENTS = frozenset({
    "os.listdir", "os.scandir", "glob.glob", "glob.glob/2", "os.walk",
    "shutil.copyfile", "shutil.copytree", "shutil.make_archive",
})
_PATH_WRITE_EVENTS = frozenset({
    "os.remove", "os.rmdir", "os.rename", "os.mkdir", "os.chmod", "os.chown",
    "os.link", "os.symlink", "os.truncate", "os.utime", "shutil.rmtree", "shutil.move",
})
_BLOCKED_EVENTS = frozenset({
    "os.chdir", "os.fchdir", "os.chroot", "os.mkfifo", "os.mknod",
    "gc.get_objects", "gc.get_referents", "gc.get_referrers",
})
_SAFE_PROC_NAMES = ("auxv", "status", "stat", "cgroup", "limits")
_LANDLOCK_SYSTEM_RO_PATHS = (
    "/dev/urandom",
    "/sys/devices/system/cpu",
    "/etc/ld.so.cache",
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/resolv.conf",
    "/usr/lib",
    "/usr/lib64",
    "/lib",
    "/lib64",
    "/usr/local/lib",
)

# Linux Landlock UAPI constants (kernel >= 5.13, x86_64 and aarch64 syscall numbers).
_PR_SET_NO_NEW_PRIVS = 38
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1

_LL_EXECUTE = 1 << 0
_LL_WRITE_FILE = 1 << 1
_LL_READ_FILE = 1 << 2
_LL_READ_DIR = 1 << 3
_LL_REMOVE_DIR = 1 << 4
_LL_REMOVE_FILE = 1 << 5
_LL_MAKE_DIR = 1 << 7
_LL_MAKE_REG = 1 << 8
_LL_MAKE_SYM = 1 << 12
_LL_REFER = 1 << 13
_LL_TRUNCATE = 1 << 14


def _safe_proc_paths() -> frozenset:
    paths = set()
    pid = os.getpid()
    for name in _SAFE_PROC_NAMES:
        paths.add(f"/proc/self/{name}")
        paths.add(f"/proc/{pid}/{name}")
        try:
            paths.add(os.path.realpath(f"/proc/self/{name}"))
        except OSError:
            pass
    return frozenset(paths)


def _landlock_ro_paths(read_roots: Iterable[str]) -> List[str]:
    return [
        *read_roots,
        *_LANDLOCK_SYSTEM_RO_PATHS,
        *(f"/proc/self/{n}" for n in _SAFE_PROC_NAMES),
    ]


def _apply_landlock(read_roots: Iterable[str], write_roots: Iterable[str]) -> bool:
    """Opportunistically restrict filesystem access via Linux Landlock LSM (kernel >= 5.13).

    Uses zero-dependency ctypes syscalls BEFORE the audit hook is installed and ctypes is
    forbidden. Silently returns False on non-Linux hosts or older kernels (ENOSYS/EOPNOTSUPP).
    """
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "aarch64", "arm64"):
        return False
    try:
        import ctypes

        class _RulesetAttr(ctypes.Structure):
            _fields_ = [("handled_access_fs", ctypes.c_uint64)]

        class _PathBeneathAttr(ctypes.Structure):
            _pack_ = 1
            _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        libc.prctl.restype = ctypes.c_int

        abi = libc.syscall(
            ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET),
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION),
        )
        if abi < 1:
            err = ctypes.get_errno()
            if err in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM):
                return False
            return False

        handled_fs = (1 << 13) - 1
        if abi >= 2:
            handled_fs |= _LL_REFER
        if abi >= 3:
            handled_fs |= _LL_TRUNCATE

        attr = _RulesetAttr(handled_access_fs=handled_fs)
        ruleset_fd = int(libc.syscall(
            ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET),
            ctypes.byref(attr),
            ctypes.c_size_t(ctypes.sizeof(attr)),
            ctypes.c_uint32(0),
        ))
        if ruleset_fd < 0:
            return False

        o_path = getattr(os, "O_PATH", os.O_RDONLY) | getattr(os, "O_CLOEXEC", 0)
        read_dir_mask = (_LL_READ_FILE | _LL_READ_DIR | _LL_EXECUTE) & handled_fs
        read_file_mask = (_LL_READ_FILE | _LL_EXECUTE) & handled_fs
        write_dir_mask = (
            _LL_READ_FILE | _LL_READ_DIR | _LL_WRITE_FILE | _LL_REMOVE_DIR | _LL_REMOVE_FILE
            | _LL_MAKE_DIR | _LL_MAKE_REG | _LL_MAKE_SYM | _LL_REFER | _LL_TRUNCATE
        ) & handled_fs
        write_file_mask = (_LL_READ_FILE | _LL_WRITE_FILE | _LL_TRUNCATE) & handled_fs

        def _add_path(path: str, writable: bool) -> None:
            try:
                fd = os.open(path, o_path)
            except OSError:
                return
            try:
                is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
                access = (write_dir_mask if is_dir else write_file_mask) if writable else (
                    read_dir_mask if is_dir else read_file_mask
                )
                rule = _PathBeneathAttr(allowed_access=access, parent_fd=fd)
                libc.syscall(
                    ctypes.c_long(_SYS_LANDLOCK_ADD_RULE),
                    ctypes.c_int(ruleset_fd),
                    ctypes.c_uint32(_LANDLOCK_RULE_PATH_BENEATH),
                    ctypes.byref(rule),
                    ctypes.c_uint32(0),
                )
            except OSError:
                pass
            finally:
                os.close(fd)

        try:
            for p in _landlock_ro_paths(read_roots):
                _add_path(p, writable=False)
            for p in [*write_roots, "/dev/null"]:
                _add_path(p, writable=True)

            if libc.prctl(
                ctypes.c_int(_PR_SET_NO_NEW_PRIVS),
                ctypes.c_ulong(1),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
            ) != 0:
                return False

            res = libc.syscall(
                ctypes.c_long(_SYS_LANDLOCK_RESTRICT_SELF),
                ctypes.c_int(ruleset_fd),
                ctypes.c_uint32(0),
            )
            return res == 0
        finally:
            os.close(ruleset_fd)
    except Exception:
        return False


def _apply_rlimits(timeout_s: int) -> None:
    """Apply conservative resource limits without failing if already constrained."""
    try:
        import resource
    except ImportError:
        return
    limits = [
        (resource.RLIMIT_CPU, max(timeout_s * 4, 300)),
        (resource.RLIMIT_FSIZE, 256 * 1024 * 1024),
        (resource.RLIMIT_NOFILE, 512),
    ]
    for res, want in limits:
        try:
            soft, hard = resource.getrlimit(res)
            target = min(want, hard) if hard != resource.RLIM_INFINITY else want
            if soft == resource.RLIM_INFINITY or soft > target:
                resource.setrlimit(res, (target, hard))
        except (OSError, ValueError):
            pass


class Confinement:
    """The access rules, separated from the hook so they can be unit-tested without installing it."""

    def __init__(self, read_roots: Iterable[str], write_roots: Iterable[str],
                 allowed_addr: Optional[Tuple[str, int]] = None, native_roots: Iterable[str] = ()) -> None:
        self.write_roots = [self._norm(p) for p in write_roots if p]
        self.native_roots = [self._norm(p) for p in native_roots if p]
        self.read_roots = [self._norm(p) for p in read_roots if p] + self.write_roots
        self.allowed_addr = allowed_addr

    @staticmethod
    def _norm(p: str) -> str:
        return os.path.realpath(os.path.abspath(os.fsdecode(p)))

    @staticmethod
    def _under(path: str, roots: Iterable[str]) -> bool:
        return any(path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots)

    def may_read(self, path) -> bool:
        if isinstance(path, int):          # an fd the interpreter already holds
            return True
        p = self._norm(path)
        if p in ("/dev/null", "/dev/urandom") or p == "/sys/devices/system/cpu" or p.startswith("/sys/devices/system/cpu/"):
            return True
        if p in _safe_proc_paths():
            return True
        return self._under(p, self.read_roots)

    def may_write(self, path) -> bool:
        if isinstance(path, int):
            return True
        p = self._norm(path)
        return p == "/dev/null" or self._under(p, self.write_roots)

    def check(self, event: str, args: tuple) -> None:
        hook, _, _ = _make_confinement_closures(self)
        hook(event, args)


def _make_confinement_closures(
    conf: Confinement,
) -> Tuple[Callable[[str, tuple], None], Callable[[object], bool], Callable[[object], bool]]:
    """Build immutable audit-hook and path-check closures capturing all state and stdlib refs.

    Because roots are frozen into tuples and stdlib functions are bound as locals at creation
    time, mutating `Confinement.check`, `conf.read_roots`, or `os.path.realpath` inside user
    code has zero effect on the installed hook or native-reader guards.
    """
    read_roots = tuple(conf.read_roots)
    write_roots = tuple(conf.write_roots)
    allowed_addr = (conf.allowed_addr[0], int(conf.allowed_addr[1])) if conf.allowed_addr is not None else None
    if allowed_addr is not None:
        _ahost, _aport = allowed_addr
        if _ahost in ("127.0.0.1", "localhost", "::1"):
            allowed_hosts = frozenset(("127.0.0.1", "localhost", "::1"))
        else:
            allowed_hosts = frozenset((_ahost,))
        allowed_targets = frozenset((h, _aport) for h in allowed_hosts)
    else:
        allowed_hosts = frozenset()
        allowed_targets = frozenset()
    safe_proc = _safe_proc_paths()

    _lstat = os.lstat
    _readlink = os.readlink
    _getcwd = os.getcwd
    _fspath = os.fspath
    _sep = os.sep
    _PathLike = os.PathLike
    _O_WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    _isinstance = isinstance
    _str = str
    _bytes = bytes
    _int = int
    _tuple = tuple
    _OSError = OSError
    _PermissionError = PermissionError
    _ImportError = ImportError

    _spawn_events = _SPAWN_EVENTS
    _forbidden_imports = _FORBIDDEN_IMPORTS
    _forbidden_top = _FORBIDDEN_TOP_LEVEL
    _path_read_events = _PATH_READ_EVENTS
    _path_write_events = _PATH_WRITE_EVENTS
    _blocked_events = _BLOCKED_EVENTS

    read_prefixes = tuple(r.rstrip(_sep) + _sep for r in read_roots)
    write_prefixes = tuple(r.rstrip(_sep) + _sep for r in write_roots)

    def _norm(p) -> str:
        raw = _fspath(p)
        path = raw.decode("utf-8", "surrogateescape") if _isinstance(raw, _bytes) else raw
        if not path.startswith(_sep):
            path = _getcwd() + _sep + path
        seen = {}

        def _resolve(cur: str, rest: str) -> str:
            while rest:
                part, _, rest = rest.partition(_sep)
                if not part or part == ".":
                    continue
                if part == "..":
                    if cur:
                        idx = cur.rfind(_sep)
                        cur = cur[:idx] if idx > 0 else ""
                    continue
                nxt = (cur + _sep + part) if cur else (_sep + part)
                if nxt in seen:
                    target = seen[nxt]
                    cur = target if target is not None else nxt
                    continue
                try:
                    st = _lstat(nxt)
                except _OSError:
                    cur = nxt
                    continue
                if (st.st_mode & 0o170000) == 0o120000:  # S_IFLNK
                    seen[nxt] = None
                    try:
                        link_target = _readlink(nxt)
                    except _OSError:
                        cur = nxt
                        continue
                    if link_target.startswith(_sep):
                        resolved = _resolve("", link_target.lstrip(_sep))
                    else:
                        resolved = _resolve(cur, link_target)
                    seen[nxt] = resolved
                    cur = resolved
                else:
                    cur = nxt
            return cur or _sep

        return _resolve("", path.lstrip(_sep))

    def _under_read(path: str) -> bool:
        for r, pref in zip(read_roots, read_prefixes):
            if path == r or path.startswith(pref):
                return True
        return False

    def _under_write(path: str) -> bool:
        for r, pref in zip(write_roots, write_prefixes):
            if path == r or path.startswith(pref):
                return True
        return False

    def _may_read(path) -> bool:
        if _isinstance(path, _int):
            return True
        p = _norm(path)
        if p in ("/dev/null", "/dev/urandom") or p == "/sys/devices/system/cpu" or p.startswith("/sys/devices/system/cpu/"):
            return True
        if p in safe_proc:
            return True
        return _under_read(p)

    def _may_write(path) -> bool:
        if _isinstance(path, _int):
            return True
        p = _norm(path)
        return p == "/dev/null" or _under_write(p)

    def _hook(event: str, args: tuple) -> None:
        if event == "open":
            path, mode = args[0], args[1]
            if path is None:
                return
            writing = _isinstance(mode, _str) and any(c in mode for c in "wax+")
            if _isinstance(args[2], _int) and not _isinstance(mode, _str):
                writing = bool(args[2] & _O_WRITE)
            ok = _may_write(path) if writing else _may_read(path)
            if not ok:
                raise _PermissionError(
                    f"code tool: denied: {'writing' if writing else 'reading'} {path!r} is outside "
                    "the frames dir / your code dir"
                )
        elif event in _blocked_events:
            raise _PermissionError(f"code tool: denied: {event}")
        elif event in _path_read_events:
            if args and _isinstance(args[0], (_str, _bytes, _PathLike)) and not _may_read(args[0]):
                raise _PermissionError(
                    f"code tool: denied: listing {args[0]!r} is outside the frames dir / your code dir"
                )
        elif event in _path_write_events:
            for a in args[:2]:
                if _isinstance(a, (_str, _bytes, _PathLike)) and not _may_write(a):
                    raise _PermissionError(f"code tool: denied: modifying {a!r} is outside your code dir")
        elif event in _spawn_events or event.startswith("os.exec") or event.startswith("os.spawn"):
            raise _PermissionError("code tool: denied: starting processes")
        elif event == "import":
            name = args[0]
            if _isinstance(name, _str) and (name in _forbidden_imports or name.split(".", 1)[0] in _forbidden_top):
                raise _ImportError(f"code tool: denied: importing {name!r}")
        elif event.startswith("ctypes."):
            raise _PermissionError(f"code tool: denied: {event}")
        elif event.startswith("sqlite3."):
            raise _PermissionError(f"code tool: denied: {event}")
        elif event.startswith("socket."):
            if event == "socket.__new__":
                return
            if event == "socket.connect":
                addr = args[1] if len(args) > 1 else None
                ok = False
                if allowed_targets and _isinstance(addr, _tuple) and len(addr) >= 2:
                    try:
                        target = (addr[0], _int(addr[1]))
                    except (TypeError, ValueError):
                        target = None
                    ok = target in allowed_targets
                if not ok:
                    raise _PermissionError(f"code tool: denied: network access to {addr!r}")
                return
            if event == "socket.getaddrinfo":
                host = args[0] if args else None
                port_arg = args[1] if len(args) > 1 else None
                if _isinstance(host, _bytes):
                    host = host.decode("ascii", "replace")
                if allowed_targets and host in allowed_hosts:
                    if port_arg is None:
                        return
                    try:
                        if (host, _int(port_arg)) in allowed_targets:
                            return
                    except (TypeError, ValueError):
                        pass
                raise _PermissionError(f"code tool: denied: {event}")
            raise _PermissionError(f"code tool: denied: {event}")
        elif event in ("sys.setprofile", "sys.settrace", "sys.addaudithook"):
            return

    return _hook, _may_read, _may_write


def _python_lib_roots() -> List[str]:
    """Narrow Python installation roots to stdlib, lib/lib64/include, and site-packages only."""
    dirs = set()
    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        if not prefix:
            continue
        for sub in ("lib", "lib64", "include"):
            cand = os.path.join(prefix, sub)
            if os.path.isdir(cand):
                dirs.add(cand)
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        val = sysconfig.get_path(key)
        if val and os.path.exists(val):
            dirs.add(val)
    for p in sys.path:
        if p and ("site-packages" in p or "dist-packages" in p) and os.path.exists(p):
            dirs.add(p)
    return sorted(dirs)


def confinement_from_env() -> Confinement:
    frames = os.environ.get("CARLA_PROBE_FRAMES", "")
    code_dir = os.environ.get("CARLA_PROBE_CODE_DIR", "")
    if not frames or not code_dir:
        raise SystemExit("code tool: CARLA_PROBE_FRAMES and CARLA_PROBE_CODE_DIR must be set")
    pkg = Path(__file__).resolve().parent
    # Expose only the files needed for PerceptionClient and tracebacks, never agent.py/config.yaml.
    reins_files = [
        str(pkg / name)
        for name in ("__init__.py", "perception_client.py", "code_runner.py")
        if (pkg / name).is_file()
    ]
    lib_roots = _python_lib_roots()
    addr = None
    raw = os.environ.get("CARLA_PROBE_PERCEPTION_ADDR", "").strip()
    if raw:
        host, port = raw.rsplit(":", 1)
        addr = (host, int(port))
    site = [p for p in sys.path if p and ("site-packages" in p or "dist-packages" in p)]
    # Extra read-only roots (os.pathsep-separated): set only for the post-drive review,
    # never in a driving session.
    extra = [p for p in os.environ.get("CARLA_PROBE_EXTRA_READ", "").split(os.pathsep) if p]
    return Confinement(
        read_roots=[frames, *reins_files, *lib_roots, *extra],
        write_roots=[code_dir],
        allowed_addr=addr,
        native_roots=site,
    )


def _guard_native_readers(
    conf_or_may_read,
    may_write: Optional[Callable[[object], bool]] = None,
) -> None:
    """Wrap OpenCV C++ file readers/writers where the Python audit hook cannot see syscalls.

    Guards both top-level `cv2` and underlying `cv2.cv2` (when present), rejecting URL schemes
    containing `://` and enforcing read/write confinement on construction and `.open()`/`.load()`.
    """
    try:
        import cv2
    except Exception:
        return

    if isinstance(conf_or_may_read, Confinement):
        _, may_read_fn, may_write_fn = _make_confinement_closures(conf_or_may_read)
    else:
        may_read_fn = conf_or_may_read
        may_write_fn = may_write if may_write is not None else (lambda _p: False)

    _fsdecode = os.fsdecode
    _isinstance = isinstance
    _PathLike = os.PathLike
    _PermissionError = PermissionError
    _fs_write_mask = getattr(cv2, "FILE_STORAGE_WRITE", 1) | getattr(cv2, "FILE_STORAGE_APPEND", 2)
    _fs_memory_flag = getattr(cv2, "FILE_STORAGE_MEMORY", 4)

    def _check_read(path) -> None:
        if _isinstance(path, (str, bytes, _PathLike)):
            raw = _fsdecode(path)
            if "://" in raw:
                raise _PermissionError(f"code tool: denied: URL scheme in {path!r}")
            if not may_read_fn(raw):
                raise _PermissionError(
                    f"code tool: denied: reading {path!r} is outside the frames dir / your code dir"
                )

    def _check_write(path) -> None:
        if not _isinstance(path, (str, bytes, _PathLike)):
            raise _PermissionError(f"code tool: denied: writing {path!r} is outside your code dir")
        raw = _fsdecode(path)
        if "://" in raw:
            raise _PermissionError(f"code tool: denied: URL scheme in {path!r}")
        if not may_write_fn(raw):
            raise _PermissionError(f"code tool: denied: writing {path!r} is outside your code dir")

    def _check_filestorage(path, flags=0) -> None:
        if not _isinstance(path, (str, bytes, _PathLike)):
            return
        try:
            f_int = int(flags)
        except (TypeError, ValueError):
            f_int = 0
        if f_int & _fs_memory_flag:
            return
        if f_int & _fs_write_mask:
            _check_write(path)
        else:
            _check_read(path)

    class _GuardedObj:
        __slots__ = ("_obj", "_guards")

        def __init__(self, obj, guards):
            object.__setattr__(self, "_obj", obj)
            object.__setattr__(self, "_guards", guards)

        def __getattr__(self, name):
            guards = object.__getattribute__(self, "_guards")
            attr = getattr(object.__getattribute__(self, "_obj"), name)
            if name in guards:
                return guards[name](attr)
            return attr

        def __getitem__(self, key):
            return object.__getattribute__(self, "_obj")[key]

        def __enter__(self):
            inner = object.__getattribute__(self, "_obj")
            if hasattr(inner, "__enter__"):
                inner.__enter__()
            return self

        def __exit__(self, *exc):
            inner = object.__getattribute__(self, "_obj")
            if hasattr(inner, "__exit__"):
                return inner.__exit__(*exc)
            return False

    def _guarded_read(fn):
        def wrapper(*a, **k):
            if a:
                _check_read(a[0])
            elif "filename" in k:
                _check_read(k["filename"])
            elif "path" in k:
                _check_read(k["path"])
            return fn(*a, **k)
        wrapper.__doc__ = getattr(fn, "__doc__", None)
        return wrapper

    def _guarded_write(fn):
        def wrapper(*a, **k):
            if a:
                _check_write(a[0])
            elif "filename" in k:
                _check_write(k["filename"])
            elif "path" in k:
                _check_write(k["path"])
            else:
                raise _PermissionError("code tool: denied: missing output path")
            return fn(*a, **k)
        wrapper.__doc__ = getattr(fn, "__doc__", None)
        return wrapper

    def _guarded_videocapture(cls):
        def wrapper(*a, **k):
            if a:
                _check_read(a[0])
            elif "filename" in k:
                _check_read(k["filename"])
            obj = cls(*a, **k)
            return _GuardedObj(obj, {"open": _guarded_read})
        wrapper.__doc__ = getattr(cls, "__doc__", None)
        return wrapper

    def _guarded_videowriter(cls):
        def wrapper(*a, **k):
            if a:
                _check_write(a[0])
            elif "filename" in k:
                _check_write(k["filename"])
            obj = cls(*a, **k)
            return _GuardedObj(obj, {"open": _guarded_write})
        wrapper.__doc__ = getattr(cls, "__doc__", None)
        return wrapper

    def _guarded_cascade(cls):
        def wrapper(*a, **k):
            if a:
                _check_read(a[0])
            elif "filename" in k:
                _check_read(k["filename"])
            obj = cls(*a, **k)
            return _GuardedObj(obj, {"load": _guarded_read})
        wrapper.__doc__ = getattr(cls, "__doc__", None)
        return wrapper

    def _filestorage_paths(a, k):
        paths = []
        if a:
            paths.append(a[0])
        for key in ("filename", "source"):
            if key in k and k[key] is not None:
                paths.append(k[key])
        return paths

    def _guarded_filestorage_open(fn):
        def wrapper(*a, **k):
            flags = a[1] if len(a) > 1 else k.get("flags", 0)
            for path in _filestorage_paths(a, k):
                _check_filestorage(path, flags)
            return fn(*a, **k)
        wrapper.__doc__ = getattr(fn, "__doc__", None)
        return wrapper

    def _guarded_filestorage(cls):
        def wrapper(*a, **k):
            flags = a[1] if len(a) > 1 else k.get("flags", 0)
            for path in _filestorage_paths(a, k):
                _check_filestorage(path, flags)
            obj = cls(*a, **k)
            return _GuardedObj(obj, {"open": _guarded_filestorage_open})
        wrapper.__doc__ = getattr(cls, "__doc__", None)
        return wrapper

    targets = [cv2]
    sub = getattr(cv2, "cv2", None)
    if sub is not None and sub is not cv2:
        targets.append(sub)

    for mod in targets:
        for name in ("imread", "imreadmulti", "imcount", "haveImageReader", "imreadanimation"):
            if hasattr(mod, name):
                setattr(mod, name, _guarded_read(getattr(mod, name)))
        for name in ("imwrite", "imwritemulti", "imwriteanimation"):
            if hasattr(mod, name):
                setattr(mod, name, _guarded_write(getattr(mod, name)))
        if hasattr(mod, "VideoCapture"):
            setattr(mod, "VideoCapture", _guarded_videocapture(getattr(mod, "VideoCapture")))
        if hasattr(mod, "VideoWriter"):
            setattr(mod, "VideoWriter", _guarded_videowriter(getattr(mod, "VideoWriter")))
        if hasattr(mod, "FileStorage"):
            setattr(mod, "FileStorage", _guarded_filestorage(getattr(mod, "FileStorage")))
        for name in ("CascadeClassifier", "HOGDescriptor"):
            if hasattr(mod, name):
                setattr(mod, name, _guarded_cascade(getattr(mod, name)))
        dnn = getattr(mod, "dnn", None)
        if dnn is not None:
            for name in (
                "readNet", "readNetFromCaffe", "readNetFromDarknet", "readNetFromModelOptimizer",
                "readNetFromONNX", "readNetFromTensorflow", "readNetFromTorch", "readNetFromTFLite",
            ):
                if hasattr(dnn, name):
                    orig = getattr(dnn, name)

                    def _make_dnn_guard(fn):
                        def wrapper(*a, **k):
                            for arg in a:
                                if _isinstance(arg, (str, bytes, _PathLike)) and arg:
                                    _check_read(arg)
                            for v in k.values():
                                if _isinstance(v, (str, bytes, _PathLike)) and v:
                                    _check_read(v)
                            return fn(*a, **k)
                        return wrapper

                    setattr(dnn, name, _make_dnn_guard(orig))


def _guard_os_and_signal() -> None:
    """Wrap os/posix dir_fd & special-file calls and disarm signal.alarm/signal tampering."""
    _PermissionError = PermissionError

    def _refuse(msg: str):
        def _blocked(*_a, **_k):
            raise _PermissionError(f"code tool: denied: {msg}")
        return _blocked

    def _no_dir_fd(fn):
        def wrapper(*a, **k):
            if (
                k.get("dir_fd") is not None
                or k.get("src_dir_fd") is not None
                or k.get("dst_dir_fd") is not None
            ):
                raise _PermissionError("code tool: denied: dir_fd is not allowed")
            return fn(*a, **k)
        wrapper.__doc__ = getattr(fn, "__doc__", None)
        return wrapper

    os_mods = [os]
    posix_mod = sys.modules.get("posix")
    if posix_mod is not None and posix_mod is not os:
        os_mods.append(posix_mod)

    dir_fd_funcs = (
        "open", "mkdir", "unlink", "remove", "rmdir", "rename", "replace",
        "link", "symlink", "chmod", "chown", "utime", "stat", "lstat",
    )
    for mod in os_mods:
        for special in ("mkfifo", "mknod"):
            if hasattr(mod, special):
                setattr(mod, special, _refuse(f"os.{special}"))
        for name in dir_fd_funcs:
            if hasattr(mod, name):
                setattr(mod, name, _no_dir_fd(getattr(mod, name)))

    sig_mods = [signal]
    raw_sig = sys.modules.get("_signal")
    if raw_sig is not None and raw_sig is not signal:
        sig_mods.append(raw_sig)

    for mod in sig_mods:
        for name in ("alarm", "setitimer", "signal", "pause"):
            if hasattr(mod, name):
                setattr(mod, name, _refuse(f"signal.{name}"))


def _install_confinement(conf: Confinement) -> None:
    """Install the audit hook and native/OS guards so closures never live on main()'s stack frame."""
    hook, _, _ = _make_confinement_closures(conf)
    _guard_native_readers(conf)
    _guard_os_and_signal()
    sys.addaudithook(hook)


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    half = MAX_OUTPUT_CHARS // 2
    return f"{text[:half]}\n... [{len(text) - MAX_OUTPUT_CHARS} chars cut: print less] ...\n{text[-half:]}"


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    script = os.path.realpath(argv[0])
    conf = confinement_from_env()
    if not conf._under(script, conf.write_roots) or not script.endswith(".py"):
        print(f"code tool: the script must be a .py file in your code dir ({os.environ.get('CARLA_PROBE_CODE_DIR')})")
        return 2

    # Pre-import what scripts and runpy commonly need BEFORE Landlock and the audit hook,
    # so import-time plugin scans run before confinement locks down.
    for mod in (
        "numpy", "cv2", "json", "math", "urllib.request", "urllib.parse", "base64",
        "pathlib", "collections", "pkgutil", "typing", "dataclasses", "re", "io",
        "reins.perception_client",
    ):
        try:
            __import__(mod)
        except Exception:
            pass

    # Opportunistic kernel-level Landlock confinement (no-op on kernels < 5.13).
    _apply_landlock(conf.read_roots, conf.write_roots)
    # Remove ctypes/_ctypes loaded for Landlock so user scripts cannot access them via sys.modules.
    for mod_name in list(sys.modules):
        if mod_name in ("ctypes", "_ctypes") or mod_name.startswith("ctypes."):
            sys.modules.pop(mod_name, None)

    _apply_rlimits(TIMEOUT_S)

    os.chdir(os.environ["CARLA_PROBE_CODE_DIR"])
    sys.path[:0] = [os.environ["CARLA_PROBE_CODE_DIR"]]
    sys.argv = [script, *argv[1:]]

    out = io.StringIO()
    real_stdout, real_stderr = sys.stdout, sys.stderr
    real_dunder_stdout, real_dunder_stderr = sys.__stdout__, sys.__stderr__
    sys.stdout = sys.stderr = sys.__stdout__ = sys.__stderr__ = out

    def _timeout(signum, frame):
        raise TimeoutError(f"code tool: script exceeded {TIMEOUT_S} s")

    _orig_alarm = signal.alarm
    signal.signal(signal.SIGALRM, _timeout)
    _orig_alarm(TIMEOUT_S)
    _install_confinement(conf)
    del conf

    rc = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        rc = int(e.code) if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        traceback.print_exc(limit=6, file=out)
        rc = 1
    finally:
        _orig_alarm(0)
        sys.stdout, sys.stderr = real_stdout, real_stderr
        sys.__stdout__, sys.__stderr__ = real_dunder_stdout, real_dunder_stderr
    real_stdout.write(_truncate(out.getvalue()))
    real_stdout.flush()
    return rc


if __name__ == "__main__":
    sys.exit(main())
