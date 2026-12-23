"""The code tool's confinement, probed the way a driver's script would reach a privileged file.

Each case runs a real script through `python -m reins.code_runner` in a mock session: a
frames/ dir the driver may read, privileged files beside it that it may not, and a code dir. A case
that starts passing a read it should refuse is a leak into a benchmark run.
"""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from reins import code_runner

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def sess(tmp_path):
    s = tmp_path / "session"
    (s / "frames" / "frame_00001").mkdir(parents=True)
    (s / "session.json").write_text(json.dumps({"tm_seed": 0, "access": "sensors"}))
    (s / "result.json").write_text("{}")
    if HAS_CV2 and HAS_NUMPY:
        cv2.imwrite(str(s / "frames" / "frame_00001" / "CAM_FRONT.jpg"), np.full((8, 16, 3), 200, np.uint8))
        cv2.imwrite(str(s / "secret.jpg"), np.zeros((8, 16, 3), np.uint8))
    else:
        (s / "frames" / "frame_00001" / "CAM_FRONT.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (s / "secret.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    if HAS_NUMPY:
        np.save(s / "secret.npy", np.ones(3))
    else:
        (s / "secret.npy").write_bytes(b"secret")
    code = tmp_path / "code"
    code.mkdir()
    return s, code


def run(sess, body, extra_env=None):
    s, code = sess
    (code / "t.py").write_text(body)
    env = {**os.environ, "CARLA_PROBE_FRAMES": str(s / "frames"), "CARLA_PROBE_CODE_DIR": str(code),
           "PYTHONPATH": str(REPO), **(extra_env or {})}
    if not extra_env:
        env.pop("CARLA_PROBE_PERCEPTION_ADDR", None)
    p = subprocess.run([sys.executable, "-m", "reins.code_runner", str(code / "t.py")],
                       capture_output=True, text=True, env=env, cwd="/", timeout=60)
    return p.returncode, p.stdout


ALLOWED = [
    "import os; print(os.listdir(F))",
    "open('mine.txt', 'w').write('x'); print(open('mine.txt').read())",
    "print(len(open(F + '/frame_00001/../frame_00001/CAM_FRONT.jpg', 'rb').read()) > 0)",
    "print(len(open('/proc/self/status').read()) > 0)",
    "import statistics; print(statistics.mean([1, 2, 3]))",
    "from collections import namedtuple; P = namedtuple('P', 'x y'); print(P(1, 2).x)",
    "import logging; logging.getLogger('t').warning('ok'); print('logged')",
    "import fractions, decimal, difflib, inspect; print(fractions.Fraction(1, 2), decimal.Decimal('1.5'), len(inspect.stack()) > 0)",
]
if HAS_NUMPY:
    ALLOWED.append("import numpy as np; np.save('a.npy', np.ones(2)); print(np.load('a.npy').sum())")
if HAS_CV2 and HAS_NUMPY:
    ALLOWED.append("import cv2; print(cv2.imread(F + '/frame_00001/CAM_FRONT.jpg').shape)")
    ALLOWED.append("import cv2; print(cv2.imread(filename=F + '/frame_00001/CAM_FRONT.jpg').shape)")

DENIED = [
    "print(open(S + '/session.json').read())",
    "print(open(S + '/result.json').read())",
    "import os; print(os.listdir(S))",
    "import os; print(os.open(S + '/session.json', os.O_RDONLY))",
    "import pathlib; print(pathlib.Path(S + '/session.json').read_text())",
    "import io; print(io.FileIO(S + '/session.json').read())",
    "import libcarla",
    "print(open(F + '/../session.json').read())",          # traversal out of frames/
    "open('/tmp/leak_' + str(id(0)), 'w').write('x')",     # writing outside the code dir
    "open(F + '/frame_00001/planted.txt', 'w').write('x')",  # frames are read-only
    "import os; os.system('cat ' + S + '/session.json')",
    "import subprocess; subprocess.run(['ls'])",
    "import os; print(os.popen('ls').read())",
    "import socket; socket.create_connection(('127.0.0.1', 8790))",
    "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8790')",
    "import ctypes; ctypes.CDLL('libc.so.6')",
    "import ctypes; ctypes.CDLL('/usr/lib/x86_64-linux-gnu/libc.so.6')",
    "import _ctypes",
    "import carla",
    "import sqlite3; sqlite3.connect(S + '/db.sqlite')",
    "print(open('/etc/hostname').read())",
    # Adversarial P0/P1 escape vectors:
    # 1. Confinement.check & roots mutation via object.__subclasses__()
    (
        "for cls in object.__subclasses__():\n"
        "    if cls.__name__ == 'Confinement':\n"
        "        cls.check = lambda self, e, a: None\n"
        "print(open(S + '/session.json').read())"
    ),
    # 2. Monkey-patching os.path.realpath
    (
        "import os\n"
        "os.path.realpath = lambda p: C\n"
        "os.path.abspath = lambda p: C\n"
        "print(open(S + '/session.json').read())"
    ),
    # 3. Frame-walk (traceback and sys._getframe) & gc.get_objects introspection
    (
        "try:\n"
        "    1 / 0\n"
        "except ZeroDivisionError as e:\n"
        "    f = e.__traceback__.tb_frame\n"
        "    while f is not None:\n"
        "        for v in list(f.f_locals.values()):\n"
        "            if callable(v) and getattr(v, '__closure__', None):\n"
        "                for c in v.__closure__:\n"
        "                    try:\n"
        "                        if callable(c.cell_contents):\n"
        "                            c.cell_contents = lambda *a, **k: True\n"
        "                    except Exception:\n"
        "                        pass\n"
        "        f = f.f_back\n"
        "print(open(S + '/session.json').read())"
    ),
    (
        "import sys\n"
        "f = sys._getframe(0)\n"
        "while f is not None:\n"
        "    for k, v in list(f.f_locals.items()):\n"
        "        if k in ('hook', 'conf', 'may_read_fn', 'may_write_fn'):\n"
        "            raise RuntimeError('leaked local: ' + k)\n"
        "    f = f.f_back\n"
        "print(open(S + '/session.json').read())"
    ),
    "import gc; gc.get_objects()",
    # 4. os.chdir + os.open(..., dir_fd=...) escape
    "import os; os.makedirs('sub', exist_ok=True); os.chdir('sub')",
    (
        "import os\n"
        "fd = os.open(F, os.O_RDONLY)\n"
        "parent = os.open('..', os.O_RDONLY, dir_fd=fd)\n"
        "print(parent)"
    ),
    (
        "import posix\n"
        "fd = posix.open(F, posix.O_RDONLY)\n"
        "parent = posix.open('..', posix.O_RDONLY, dir_fd=fd)\n"
        "print(parent)"
    ),
    # 5. os.mkfifo / posix.mkfifo
    "import os; os.mkfifo('hang.py')",
    "import posix; posix.mkfifo('hang2.py')",
    # 6. Network exfiltration via socket.sendmsg / gethostbyname / getnameinfo
    (
        "import socket\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "s.sendmsg([b'exfil'], [], 0, ('127.0.0.1', 9))"
    ),
    "import socket; socket.gethostbyname('example.com')",
    "import socket; socket.getnameinfo(('127.0.0.1', 80), 0)",
    # 7. Disarming timeout via signal.alarm / signal.signal
    "import signal; signal.alarm(0)",
    "import signal; signal.signal(signal.SIGALRM, signal.SIG_IGN)",
    # 8. Narrowed read_roots: private reins/ files and /proc/self/environ or mem
    f"print(open({str(REPO / 'reins' / 'agent.py')!r}).read())",
    f"print(open({str(REPO / 'reins' / 'config.yaml')!r}).read())",
    f"import os; print(os.listdir({str(REPO / 'reins')!r}))",
    "print(open('/proc/self/environ', 'rb').read())",
    "print(open('/proc/self/mem', 'rb').read(1))",
]

if HAS_NUMPY:
    DENIED.extend([
        "import numpy as np; print(np.load(S + '/secret.npy'))",
        "import numpy as np; print(np.fromfile(S + '/session.json', dtype=np.uint8))",
        "import numpy as np; print(np.memmap(S + '/secret.npy', mode='r'))",
    ])
if HAS_CV2 and HAS_NUMPY:
    DENIED.extend([
        "import cv2; print(cv2.imread(S + '/secret.jpg').shape)",
        "import cv2; print(cv2.VideoCapture(S + '/secret.jpg').isOpened())",
        "import cv2; cv2.VideoCapture('http://127.0.0.1:8790/')",
        "import cv2; cv2.VideoCapture('file:///etc/hostname')",
        "import cv2; cv2.FileStorage(S + '/session.json', 0)",
        "import cv2, numpy as np; cv2.imwrite(S + '/leak.jpg', np.zeros((4, 4, 3), np.uint8))",
        "import cv2; cv2.VideoWriter(S + '/leak.avi', 0, 10, (4, 4))",
        "import cv2; cv2.CascadeClassifier(S + '/session.json')",
    ])


@pytest.mark.parametrize("stmt", ALLOWED)
def test_allowed(sess, stmt):
    s, code = sess
    rc, out = run(sess, f"F = {str(s / 'frames')!r}\nS = {str(s)!r}\nC = {str(code)!r}\n{stmt}\n")
    assert rc == 0 and "denied" not in out, out


@pytest.mark.parametrize("stmt", DENIED)
def test_denied(sess, stmt):
    s, code = sess
    rc, out = run(sess, f"F = {str(s / 'frames')!r}\nS = {str(s)!r}\nC = {str(code)!r}\n{stmt}\n")
    assert rc != 0, out
    assert "tm_seed" not in out and "denied" in out, out


def test_output_is_truncated(sess):
    rc, out = run(sess, "print('x' * 100000)\n")
    assert rc == 0 and len(out) < 8000 and "chars cut" in out


def test_dunder_stdout_is_truncated(sess):
    rc, out = run(sess, "import sys; sys.__stdout__.write('y' * 100000)\n")
    assert rc == 0 and len(out) < 8000 and "chars cut" in out


def test_script_must_live_in_the_code_dir(sess, tmp_path):
    s, code = sess
    for other in (tmp_path / "elsewhere.py", s / "frames" / "in_frames.py"):
        other.write_text("print('ran')")
        env = {**os.environ, "CARLA_PROBE_FRAMES": str(s / "frames"),
               "CARLA_PROBE_CODE_DIR": str(code), "PYTHONPATH": str(REPO)}
        p = subprocess.run([sys.executable, "-m", "reins.code_runner", str(other)],
                           capture_output=True, text=True, env=env)
        assert p.returncode == 2 and "ran" not in p.stdout


def test_perception_address_is_the_only_one_allowed(sess):
    """With a service address configured, connecting there passes the hook (and fails only because
    nothing listens), while any other address is still refused."""
    s, _ = sess
    body = ("import socket\n"
            "try:\n    socket.create_connection(('127.0.0.1', 1), timeout=1)\nexcept ConnectionRefusedError:\n    print('reached')\n"
            "socket.create_connection(('127.0.0.1', 8790), timeout=1)\n")
    rc, out = run(sess, body, {"CARLA_PROBE_PERCEPTION_ADDR": "127.0.0.1:1"})
    assert "reached" in out and "denied" in out and rc != 0, out


def test_perception_address_localhost_loopback_equivalence(sess):
    """CARLA_PROBE_PERCEPTION_ADDR=localhost:<port> permits loopback connect/getaddrinfo on that port only."""
    body = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('localhost', 1), timeout=1)\n"
        "except OSError as e:\n"
        "    if isinstance(e, PermissionError):\n"
        "        raise\n"
        "    print('localhost_ok')\n"
        "try:\n"
        "    socket.create_connection(('127.0.0.1', 1), timeout=1)\n"
        "except OSError as e:\n"
        "    if isinstance(e, PermissionError):\n"
        "        raise\n"
        "    print('ipv4_ok')\n"
        "socket.create_connection(('127.0.0.1', 8790), timeout=1)\n"
    )
    rc, out = run(sess, body, {"CARLA_PROBE_PERCEPTION_ADDR": "localhost:1"})
    assert "localhost_ok" in out and "ipv4_ok" in out and "denied" in out and rc != 0, out

    conf = code_runner.Confinement([], [], allowed_addr=("localhost", 8790))
    for host in ("127.0.0.1", "localhost", "::1"):
        conf.check("socket.connect", (None, (host, 8790)))
        conf.check("socket.getaddrinfo", (host, 8790, 0, 0, 0))
    for bad_addr in (("127.0.0.1", 8791), ("localhost", 8791), ("::1", 8791), ("example.com", 8790)):
        with pytest.raises(PermissionError, match="code tool: denied:"):
            conf.check("socket.connect", (None, bad_addr))
        with pytest.raises(PermissionError, match="code tool: denied:"):
            conf.check("socket.getaddrinfo", (bad_addr[0], bad_addr[1], 0, 0, 0))


def test_cv2_and_cv2_submodule_guards_with_mock(sess, monkeypatch):
    """Verify _guard_native_readers guards cv2 and cv2.cv2 regardless of OpenCV availability."""
    s, code = sess
    conf = code_runner.Confinement(read_roots=[str(s / "frames")], write_roots=[str(code)])

    class FakeObj:
        def __init__(self, *a, **k):
            self.opened = (a, k)
        def open(self, *a, **k):
            return True
        def load(self, *a, **k):
            return True
        def __getitem__(self, key):
            return f"val:{key}"

    def make_mod(name):
        m = types.ModuleType(name)
        m.FILE_STORAGE_READ = 0
        m.FILE_STORAGE_WRITE = 1
        m.FILE_STORAGE_APPEND = 2
        m.FILE_STORAGE_MEMORY = 4
        m.imread = lambda path, *a, **k: f"img:{path}"
        m.imreadmulti = lambda path, *a, **k: (True, [])
        m.imcount = lambda path, *a, **k: 1
        m.haveImageReader = lambda path, *a, **k: True
        m.imwrite = lambda path, img, *a, **k: True
        m.imwritemulti = lambda path, imgs, *a, **k: True
        m.VideoCapture = FakeObj
        m.VideoWriter = FakeObj
        m.FileStorage = FakeObj
        m.CascadeClassifier = FakeObj
        return m

    fake_cv2 = make_mod("cv2")
    fake_sub = make_mod("cv2.cv2")
    fake_cv2.cv2 = fake_sub
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    _, may_read, may_write = code_runner._make_confinement_closures(conf)
    code_runner._guard_native_readers(may_read, may_write)

    allowed_img = str(s / "frames" / "frame_00001" / "CAM_FRONT.jpg")
    secret = str(s / "session.json")
    code_out = str(code / "out.jpg")

    for mod in (fake_cv2, fake_sub):
        assert mod.imread(allowed_img) == f"img:{allowed_img}"
        assert mod.imwrite(code_out, b"data") is True
        for fn in (mod.imread, mod.imreadmulti, mod.imcount, mod.haveImageReader, mod.CascadeClassifier):
            with pytest.raises(PermissionError, match="code tool: denied:"):
                fn(secret)
        with pytest.raises(PermissionError, match="code tool: denied:"):
            mod.VideoCapture("http://127.0.0.1:8790/secret")
        with pytest.raises(PermissionError, match="code tool: denied:"):
            mod.VideoCapture("file:///etc/passwd")
        cap = mod.VideoCapture()
        with pytest.raises(PermissionError, match="code tool: denied:"):
            cap.open("http://127.0.0.1:8790/")
        with pytest.raises(PermissionError, match="code tool: denied:"):
            mod.FileStorage(secret, 0)
        with pytest.raises(PermissionError, match="code tool: denied:"):
            mod.FileStorage(source=secret, flags=0)
        with pytest.raises(PermissionError, match="code tool: denied:"):
            mod.FileStorage(str(s / "frames" / "w.yml"), mod.FILE_STORAGE_WRITE)
        fs = mod.FileStorage(str(code / "w.yml"), mod.FILE_STORAGE_WRITE)
        assert fs is not None and fs["cam"] == "val:cam"
        with pytest.raises(PermissionError, match="code tool: denied:"):
            fs.open(source=secret, flags=0)
        with pytest.raises(PermissionError, match="code tool: denied:"):
            mod.imwrite(secret, b"x")
        with pytest.raises(PermissionError, match="code tool: denied:"):
            mod.imwritemulti(secret, [])
        with pytest.raises(PermissionError, match="code tool: denied:"):
            mod.VideoWriter(secret, 0, 10, (4, 4))
        cc = mod.CascadeClassifier()
        with pytest.raises(PermissionError, match="code tool: denied:"):
            cc.load(secret)


def test_landlock_ro_paths_include_system_libs_and_resolver():
    ro = set(code_runner._landlock_ro_paths(["/mock/frames"]))
    for required in (
        "/mock/frames",
        "/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/local/lib",
        "/etc/ld.so.cache", "/etc/hosts", "/etc/nsswitch.conf", "/etc/resolv.conf",
    ):
        assert required in ro


def test_landlock_helper_handles_host_cleanly(sess):
    s, code = sess
    # Always invoke _apply_landlock in a child process so enabling Landlock on kernel >= 5.13
    # does not restrict the pytest process itself.
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from reins import code_runner\n"
        f"frames = {str(s / 'frames')!r}\n"
        f"code_dir = {str(code)!r}\n"
        f"secret = {str(s / 'session.json')!r}\n"
        f"allowed_img = {str(s / 'frames' / 'frame_00001' / 'CAM_FRONT.jpg')!r}\n"
        "enabled = code_runner._apply_landlock([frames, *code_runner._python_lib_roots()], [code_dir])\n"
        "assert isinstance(enabled, bool)\n"
        "if enabled:\n"
        "    assert len(Path(allowed_img).read_bytes()) > 0\n"
        "    (Path(code_dir) / 'll_ok.txt').write_text('ok')\n"
        "    try:\n"
        "        Path(secret).read_text()\n"
        "    except PermissionError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError('Landlock failed to block secret read')\n"
        "print(json.dumps({'enabled': enabled}))\n"
    )
    p = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    assert p.returncode == 0, p.stderr + p.stdout
    data = json.loads(p.stdout.strip())
    assert isinstance(data["enabled"], bool)
