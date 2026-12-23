import json
import socket
import threading

from reins.client import ProbeClient, parse_kv
from reins.fake_probe import FakeProbe
from reins.server import CommandServer, MAX_LINE_BYTES


def _echo_loop(server: CommandServer, n: int) -> None:
    for _ in range(n):
        cmd = server.recv()
        server.send({"ok": True, "echo": cmd})


def test_roundtrip_and_reconnect():
    server = CommandServer("127.0.0.1", 0)
    t = threading.Thread(target=_echo_loop, args=(server, 3), daemon=True)
    t.start()
    addr = f"127.0.0.1:{server.port}"

    with ProbeClient(addr) as c:
        assert c.call("tick", n=5) == {"ok": True, "echo": {"cmd": "tick", "n": 5}}

    # A dropped client puts the server back into accept; the next client carries on.
    with ProbeClient(addr) as c2:
        assert c2.call("status")["echo"] == {"cmd": "status"}
        assert c2.call("apply_plan", waypoints=[[1, 0], [2, 0]], ticks=3)["echo"]["waypoints"] == [[1, 0], [2, 0]]
    t.join(timeout=5)
    server.close()


def test_bad_json_gets_error_then_recovers():
    server = CommandServer("127.0.0.1", 0)
    t = threading.Thread(target=_echo_loop, args=(server, 1), daemon=True)
    t.start()
    sock = socket.create_connection(("127.0.0.1", server.port))
    rfile = sock.makefile("r")
    sock.sendall(b"{not json\n")
    assert json.loads(rfile.readline())["ok"] is False
    sock.sendall(b'{"nocmd": 1}\n')
    assert "cmd" in json.loads(rfile.readline())["error"]
    sock.sendall(b'{"cmd": "status"}\n')
    assert json.loads(rfile.readline())["ok"] is True
    rfile.close()
    sock.close()
    t.join(timeout=5)
    server.close()


def test_invalid_utf8_does_not_crash_server():
    server = CommandServer("127.0.0.1", 0)
    t = threading.Thread(target=_echo_loop, args=(server, 1), daemon=True)
    t.start()
    sock = socket.create_connection(("127.0.0.1", server.port))
    rfile = sock.makefile("r")
    sock.sendall(b"\xff\xfe\xfd\n")
    err = json.loads(rfile.readline())
    assert err["ok"] is False and "utf-8" in err["error"]
    sock.sendall(b'{"cmd": "status"}\n')
    assert json.loads(rfile.readline())["ok"] is True
    rfile.close()
    sock.close()
    t.join(timeout=5)
    server.close()


def test_oversized_line_is_rejected_and_server_recovers():
    server = CommandServer("127.0.0.1", 0)
    t = threading.Thread(target=_echo_loop, args=(server, 1), daemon=True)
    t.start()
    sock = socket.create_connection(("127.0.0.1", server.port))
    rfile = sock.makefile("r")
    sock.sendall(b"x" * (MAX_LINE_BYTES + 128) + b"\n")
    err = json.loads(rfile.readline())
    assert err["ok"] is False and "exceeds" in err["error"]
    rfile.close()
    sock.close()

    with ProbeClient(f"127.0.0.1:{server.port}") as c:
        assert c.call("status")["ok"] is True
    t.join(timeout=5)
    server.close()


def test_fake_probe_handles_non_dict_and_closes_clients():
    fake = FakeProbe()
    try:
        host, port = fake.addr.split(":")
        sock = socket.create_connection((host, int(port)))
        rfile = sock.makefile("r")
        for payload in (b"[]\n", b"null\n", b"123\n", b"\xff\xfe\n"):
            sock.sendall(payload)
            reply = json.loads(rfile.readline())
            assert reply["ok"] is False
        sock.sendall(b'{"cmd": "status"}\n')
        assert json.loads(rfile.readline())["ok"] is True
        fake.close()
        # Client socket was closed by fake.close(), so reading hits EOF or OSError
        try:
            assert rfile.readline() == ""
        except OSError:
            pass
        rfile.close()
        sock.close()
    finally:
        fake.close()


def test_parse_kv_json_and_strings():
    assert parse_kv(["n=3", "event=stopped", "w=[[1,2]]", "x=null"]) == {
        "n": 3, "event": "stopped", "w": [[1, 2]], "x": None,
    }
