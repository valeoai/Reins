"""The driver's side of a CARLA or AlpaSim session that runs on an HPC cluster (docs/HPC.md).

    python -m reins.hpc_relay ROUTE SESSION_DIR

reins/run.py starts it in place of scripts/run_session.sh (or run_session_alpasim.sh) when --hpc-pool is given. It answers on
127.0.0.1:$PROBE_PORT as the probe daemon would, so the MCP server and the agent do not change. Each command becomes one ssh command (reins/hpc_mailbox.py on a login node), which returns the
reply and the photos it names; these land in SESSION_DIR and the reply's paths are rewritten to it. Exits when
the session has ended and its result.json is here, with the session's exit code.

Env: HPC_HOST (ssh alias, e.g. jz3)  HPC_POOL (the job's pool directory on the cluster)
     HPC_CODE (this repo on the cluster)  HPC_LANE (0)  PROBE_PORT (8790)
     HPC_NAME (SESSION_DIR's name): the session's on the cluster, new for each attempt
     BENCHMARK (bench2drive): bench2drive, fail2drive, tail2drive, longest6, town13 or alpasim
     hpc_mailbox.PASSED_ON (ACCESS, TFV6_CAMERAS, PID_PRESET...): passed on to the session
"""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

from reins.hpc_mailbox import NAME, NOT_YET, PASSED_ON, WAIT_S
REPO = Path(__file__).resolve().parents[1]
SSH_FAILED = 255
RETRY_WAITS_S = (2, 5, 15, 30, 60, 120)         # a dropped connection; then give up
_MOVING_COMMANDS = {"apply_plan", "set_control", "hold", "tick", "run_until_event", "run_until_progress"}
_MAP_MAX_BYTES = 128 * 1024
_MAP_HELP = {
    "percept (map-first)": "reply also carries `map`, a draft text map made from this tick's cameras, and "
        "frames_dir/map.json. Refine it with code before you decide (prompts/map_first.md)",
    "map=<path>": "REQUIRED on every command that moves the car: the refined map of the CURRENT step, a text "
        "file in your code dir starting with `MAP step=<n>` and carrying `CHECKED: <views, what you found>`",
}


def ssh_prefix(host: str, lane: int) -> List[str]:
    """One connection per few lanes, kept open between commands: sshd takes 10 sessions on each by default."""
    control = Path(tempfile.gettempdir()) / f"relay-{os.getuid()}"
    # Unix domain sockets cap at ~108 bytes; leave room for %C (40 hex) and OpenSSH's temp bind suffix.
    if len(f"{control}/" + "0" * 40 + f"-{lane // 6}") + 20 > 104:
        control = Path("/tmp") / f"relay-{os.getuid()}"
    control.mkdir(mode=0o700, exist_ok=True)
    st = control.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise PermissionError(f"control socket directory {control} is not a directory owned by uid {os.getuid()}")
    if st.st_mode & 0o077:
        os.chmod(control, 0o700)
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
            "-o", "ControlMaster=auto", "-o", "ControlPersist=120", "-o", f"ControlPath={control}/%C-{lane // 6}",
            "--", host]


def cancel(host: str, code: str, pool: str, lane: int, name: str, python: str = "python3") -> bool:
    """Best-effort cancellation of a queued or running remote session."""
    command = " ".join(shlex.quote(a) for a in (python, f"{code}/reins/hpc_mailbox.py", "cancel", pool, str(lane), name))
    try:
        p = subprocess.run([*ssh_prefix(host, lane), command], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        return p.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def unpack(stream, dest: Path) -> Dict[str, Any]:
    """The tar hpc_mailbox.send wrote: its files into dest, its head returned. Regular files under dest only."""
    head: Optional[Dict[str, Any]] = None
    dest_resolved = dest.resolve()
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for m in tar:
            path = PurePosixPath(m.name)
            if not m.isreg() or not path.parts or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"refused {m.name!r} from the cluster")
            extracted = tar.extractfile(m)
            if extracted is None:
                raise ValueError(f"refused {m.name!r} from the cluster")
            data = extracted.read()
            if head is None:
                if path.parts != ("_reply.json",):
                    raise ValueError(f"refused unexpected head member {m.name!r} from the cluster")
                head = json.loads(data)
                continue
            out = (dest_resolved / Path(*path.parts)).resolve()
            if out == dest_resolved or not out.is_relative_to(dest_resolved):
                raise ValueError(f"refused {m.name!r} from the cluster")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f".{out.name}.{os.getpid()}.part")
            tmp.write_bytes(data)
            os.replace(tmp, out)
    if head is None:
        raise ValueError("an empty answer from the cluster")
    return head


def rewrite(value: Any, old: str, new: str) -> Any:
    """The reply with the cluster's session directory replaced by ours."""
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [rewrite(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: rewrite(v, old, new) for k, v in value.items()}
    return value


class Remote:
    def __init__(self, prefix: List[str], code: str, pool: str, name: str, session: Path, python: str = "python3") -> None:
        self.prefix, self.code, self.pool, self.name, self.session, self.python = prefix, code, pool, name, session, python
        self.retries = 0

    def run(self, what: str, *args: str, stdin: str = "") -> Dict[str, Any]:
        """One mailbox command, repeated until it answers. Safe to repeat: see hpc_mailbox."""
        command = " ".join(shlex.quote(a) for a in (self.python, f"{self.code}/reins/hpc_mailbox.py", what, self.pool, *args))
        waits = list(RETRY_WAITS_S)
        while True:
            with tempfile.TemporaryFile() as out:
                try:
                    p = subprocess.run([*self.prefix, command], input=stdin.encode(), stdout=out,
                                       stderr=subprocess.PIPE, timeout=WAIT_S + 60)
                except subprocess.TimeoutExpired:
                    error = f"ssh timed out after {WAIT_S + 60:.0f} s"
                else:
                    out.seek(0)
                    if p.returncode == 0:
                        try:
                            return unpack(out, self.session)
                        except (tarfile.TarError, EOFError, ValueError) as e:
                            if isinstance(e, ValueError) and str(e).startswith("refused "):
                                raise
                            error = f"cut-off answer: {e}"
                    elif p.returncode == NOT_YET:
                        waits = list(RETRY_WAITS_S)
                        continue
                    else:
                        error = f"exit {p.returncode}: {p.stderr.decode(errors='replace').strip()[-300:]}"
                        if p.returncode != SSH_FAILED:
                            raise RuntimeError(f"{what} failed on the cluster, {error}")
            if not waits:
                raise RuntimeError(f"{what}: the cluster does not answer, {error}")
            self.retries += 1
            wait = waits.pop(0)
            print(f"[relay] {what}: {error}; again in {wait} s", flush=True)
            time.sleep(wait)


class RelayMapLayer:
    """Runs map-first draft building and refined-map gating on the relay side (where perception and the
    driver's code dir live), while the HPC cluster only runs the simulator."""

    def __init__(self, builder: Any, session: Path, map_dir: Path, gate: bool = True, tok: Any = None) -> None:
        from reins import tokopt
        self.builder = builder
        self.session = session
        self.map_dir = map_dir.resolve()
        self.map_dir.mkdir(parents=True, exist_ok=True)
        self.gate = gate
        self.tok = tokopt.parse() if tok is None else tok
        self.current_step: Optional[int] = None
        self.last_status: Optional[Dict[str, Any]] = None
        self.map_rows: Tuple[int, List[str]] = (-1, [])
        self._accepted: Optional[Tuple[int, Dict[str, str]]] = None
        self._last_t: Optional[float] = None
        self._legend_sent = False

    @classmethod
    def from_env(cls, session: Path, environ: Optional[Dict[str, str]] = None) -> Optional["RelayMapLayer"]:
        e = os.environ if environ is None else environ
        if e.get("MAP_FIRST") != "1":
            return None
        import yaml
        from reins.map_builder import MapBuilder

        base = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())
        tm = dict(base["text_map"])
        alpasim = e.get("BENCHMARK", "bench2drive") == "alpasim"
        sources = [s.strip() for s in (e.get("MAP_SOURCES") or ("flexfuser,sam3" if alpasim else "tfv6,sam3")).split(",") if s.strip()]
        tm.update(
            enabled=True,
            perception_addr=e["MAP_PERCEPTION_ADDR"],
            sources=sources,
            format=e.get("MAP_FORMAT") or tm["format"],
            gate=(e.get("MAP_GATE", "1") == "1"),
            stop_zones=False,
            track_every_ticks=0,
            lidar_refine=False,
            alpasim=alpasim,
        )
        # Choose SAM 3 surround cameras from the session's config (or standard rig default)
        sess_cfg = yaml.safe_load((session / "config.yaml").read_text()) if (session / "config.yaml").is_file() else {}
        ego = (sess_cfg or {}).get("ego") or base["ego"]
        cam_ids = [c["id"] for c in (sess_cfg or {}).get("cameras") or [] if isinstance(c, dict) and "id" in c]
        default_cams = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "TFV6_1", "TFV6_3",
                        "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
        if e.get("TFV6_CAMERAS") == "1":
            cam_ids = list(dict.fromkeys([*cam_ids, "TFV6_1", "TFV6_3"]))
        tm["sam3_cams"] = [c for c in default_cams if c in cam_ids] or ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK"]
        builder = MapBuilder(tm, ego, session / "maps")
        map_dir = Path(e.get("PROBE_MAP_DIR") or session / "frames" / "refined")
        from reins import tokopt
        return cls(builder, session, map_dir, gate=tm["gate"], tok=tokopt.parse(e))

    def _check_map(self, name: str, given: Any, checked: Any = None) -> Optional[str]:
        self._accepted = None
        step = self.current_step
        how = ("percept, compare its `map` with the camera images, correct it with code (lib/textmap.py), save() it, "
               "read it, and pass its path as map=...")
        if not str(given or "").strip():
            return f"{name} needs map=<path of your refined map of step {step}>. First: {how}"
        if step is None or self.map_rows[0] != step:
            return f"{name}: you have not looked at step {step} yet, so there is no map of it to refine. First: {how}"
        if self.tok.draft_fastpath and str(given).strip().lower() == "draft":
            chk = " ".join(str(checked or "").split())
            if not chk:
                return (f'{name}: map="draft" requires checked="...": say which camera views you compared the draft '
                        "with and what you found")
            draft_path = self.session / "frames" / f"frame_{step:05d}" / "map.json"
            if not draft_path.is_file():
                return f"{name}: draft map.json missing for step {step}"
            from reins.map_lib import textmap
            data = json.loads(draft_path.read_text(errors="replace"))
            tm = textmap.TextMap(data)
            tm.data["checked"] = chk
            rendered = tm.text() + "\n"
            self._accepted = (step, {".txt": rendered, ".json": json.dumps(tm.data, indent=1)})
            return None
        path = Path(str(given))
        path = (path if path.is_absolute() else self.map_dir / path).resolve()
        if self.map_dir not in path.parents:
            return f"map={given} is not in your code dir ({self.map_dir})"
        if not path.is_file() or path.stat().st_size > _MAP_MAX_BYTES:
            return f"map={given}: no such file, or larger than {_MAP_MAX_BYTES} bytes"
        text = path.read_text(errors="replace")
        head = re.match(r"\s*MAP step=(\d+)\b", text)
        if head is None:
            return f"map={given} does not start with `MAP step=<n>`: is it the text map (.txt) that textmap's save() wrote?"
        if int(head.group(1)) != step:
            return (f"map={given} is of step {int(head.group(1))} and the car is now at step {step}: the scene has "
                    f"moved on. Look again: {how}")
        if not re.search(r"^CHECKED:\s*\S", text, re.M):
            return (f"map={given} is a draft: it has no `CHECKED: ...` line saying which camera views you compared it with "
                    "and what you found (save(checked=...) writes it)")
        rows = {" ".join(row.split()) for row in text.splitlines()}
        gone = [z for z in self.builder.zone_lines if " ".join(z.split()) not in rows]
        if gone:
            return (f"map={given}: the STOP ZONES part was changed or left out. Missing: {' | '.join(g.strip() for g in gone)}")
        accepted = {".txt": text}
        data = path.with_suffix(".json")
        if data.is_file() and data.resolve().parent == path.parent and data.stat().st_size <= 10 * _MAP_MAX_BYTES:
            accepted[".json"] = data.read_text(errors="replace")
        self._accepted = (step, accepted)
        return None

    def before_ask(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        self._accepted = None
        name = str(request.get("cmd") or "")
        if name in _MOVING_COMMANDS and not (name == "hold" and not request.get("ticks")):
            refused = self._check_map(name, request.get("map"), request.get("checked"))
            if refused is not None and self.gate:
                out: Dict[str, Any] = {"ok": False, "error": refused}
                if self.last_status is not None:
                    out["status"] = self.last_status
                return out
        return None

    def after_ask(self, request: Dict[str, Any], reply: Optional[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], float]:
        if reply is None:
            self._accepted = None
            return None, 0.0
        if reply.get("ok") and self._accepted is not None:
            step_acc, files = self._accepted
            maps_dir = self.session / "maps"
            maps_dir.mkdir(parents=True, exist_ok=True)
            for suffix, text in files.items():
                (maps_dir / f"step_{step_acc:05d}{suffix}").write_text(text)
        self._accepted = None
        if isinstance(reply.get("status"), dict):
            self.last_status = reply["status"]
            if "step" in reply["status"]:
                self.current_step = int(reply["status"]["step"])
        if request.get("cmd") == "help" and reply.get("ok") and isinstance(reply.get("commands"), dict):
            reply["commands"] = {**reply["commands"], **_MAP_HELP}
        map_s = 0.0
        cmd_name = str(request.get("cmd") or "")
        res = reply.get("result") if isinstance(reply.get("result"), dict) else {}
        was_cruise = cmd_name in ("tfv6_cruise", "flexfuser_cruise")
        if was_cruise and int(res.get("ticks_advanced") or 0) > 20 and hasattr(self.builder, "reset_after_cruise"):
            self.builder.reset_after_cruise()
        guard_mode = os.environ.get("TFV6_GUARD_MODE", "strict").strip().lower()
        skip_map = was_cruise and guard_mode in ("exception", "decision") and res.get("reason") == "ticks"
        if "frames_dir" in reply and isinstance(reply.get("observe"), dict):
            obs = reply["observe"]
            step = int(obs["step"])
            self.current_step = step
            st_dict = reply.get("status") if isinstance(reply.get("status"), dict) else {}
            sim_t = float(obs.get("sim_time") if obs.get("sim_time") is not None else (st_dict.get("sim_time") or 0.0))
            ego_st = obs.get("ego") or obs.get("ego_status") or {}
            raw_spd = ego_st.get("speed_mps") if ego_st.get("speed_mps") is not None else st_dict.get("speed_mps")
            speed = float(raw_spd or 0.0)
            pose_est = obs.get("pose_estimate") or {}
            if "yaw_deg" in pose_est:
                dt = 0.0 if self._last_t is None else max(0.0, sim_t - self._last_t)
                self.builder.tick(speed, float(pose_est["yaw_deg"]), dt)
            self._last_t = sim_t
            frame_dir = Path(reply["frames_dir"])
            if skip_map:
                reply["map_skipped"] = True
            else:
                if self.map_rows[0] != step:
                    t0 = time.monotonic()
                    nav = obs.get("nav")
                    route_nodes = (nav or {}).get("route_points_ego") or []
                    rows = self.builder.build(frame_dir, step, speed, nav, t=sim_t, route_nodes=route_nodes)
                    self.map_rows = (step, rows)
                    map_s = round(time.monotonic() - t0, 3)
                reply["map"] = self.map_rows[1]
            if self.tok.lean_probe and "legend" in obs:
                if self._legend_sent:
                    obs.pop("legend", None)
                else:
                    self._legend_sent = True
            if (frame_dir / "lights_sheet.png").is_file() and isinstance(reply.get("files"), list):
                if "lights_sheet.png" not in reply["files"]:
                    reply["files"].append("lights_sheet.png")
        return reply, map_s


_SOFT_VET_REASONS = frozenset({
    "tfv6_guard:vet_ttc",
    "tfv6_guard:vet_off_route",
    "tfv6_guard:vet_bev_offroad",
    "tfv6_guard:vet_sharp_turn",
    "tfv6_guard:vet_uncertain",
})


def _read_decision_images(frames_dir: Path) -> Tuple[Optional[bytes], Optional[bytes], List[Tuple[str, bytes]]]:
    """Read unstitched camera JPEGs unpacked by the relay for System-1.5 watchdog calls."""
    front_p = frames_dir / "CAM_FRONT.jpg"
    front = front_p.read_bytes() if front_p.is_file() else None
    back_p = frames_dir / "CAM_BACK.jpg"
    back = back_p.read_bytes() if back_p.is_file() else None
    extra: List[Tuple[str, bytes]] = []
    if back is None:
        for fname, label in (("CAM_BACK_LEFT.jpg", "REAR_LEFT (CAM_BACK_LEFT)"),
                             ("CAM_BACK_RIGHT.jpg", "REAR_RIGHT (CAM_BACK_RIGHT)")):
            p = frames_dir / fname
            if p.is_file():
                extra.append((label, p.read_bytes()))
    return front, back, extra


class Relay:
    """Serves the daemon's JSON-lines protocol from a Remote until the session ends."""

    def __init__(
        self,
        remote: Remote,
        remote_dir: str,
        port: int,
        log,
        map_layer: Optional[RelayMapLayer] = None,
        *,
        decision_addr: str = "",
        guard_mode: str = "",
        benchmark: str = "bench2drive",
    ) -> None:
        self.remote, self.remote_dir, self.log = remote, remote_dir, log
        self.map_layer = map_layer
        self.decision_addr = decision_addr.strip()
        self.guard_mode = guard_mode.strip().lower()
        self.benchmark = benchmark
        self.server = socket.create_server(("127.0.0.1", port))
        self.count, self.lock, self.over = 0, threading.Lock(), threading.Event()
        self.error: Optional[Exception] = None

    def _remote_call(self, request: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        self.count += 1
        head = self.remote.run("call", self.remote.name, f"{self.count:06d}", stdin=json.dumps(request))
        reply = head["reply"]
        reason = ((reply or {}).get("result") or {})
        if reply is None or (isinstance(reason, dict) and reason.get("reason") in ("route_end", "shutdown")):
            self.over.set()
        reply = None if reply is None else rewrite(reply, self.remote_dir, str(self.remote.session))
        return reply, head

    def _cruise_with_decision_relay(self, request: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], float]:
        """Chunk a System-1 cruise on HPC so the relay host (with internet) runs System 1.5."""
        from reins import tfv6_guard

        gcfg = dict(tfv6_guard.DECISION_GUARD_CFG)
        if self.benchmark == "alpasim":
            gcfg.update(tfv6_guard.ALPASIM_GUARD_OVERRIDES)
        default_ticks = 1800
        total_budget = max(1, min(2400, int(request.get("max_ticks", default_ticks))))
        chunk_ticks = max(4, int(request.get("decision_every_ticks") or gcfg.get("decision_every_ticks", 60)))
        first_chunk_ticks = int(gcfg.get("decision_first_ticks", 0) or 0)
        if request.get("decision_every_ticks"):
            first_chunk_ticks = 0
        user_max_speed = None if request.get("max_speed") is None else max(0.0, float(request["max_speed"]))
        cautious_left = 0
        cautious_cap: Optional[float] = None
        consec_cautious = 0
        cautious_esc = int(gcfg.get("cautious_escalate_streak", 0) or 0)
        stall_carry = 0
        vet_cd_ticks = 0
        vet_cd_kind = ""

        acc_ticks = 0
        acc_replans = 0
        acc_dec_calls = 0
        acc_caut_hits = 0
        acc_suppressed = 0
        acc_ttc_brake = 0
        acc_curv_cap = 0
        min_spd = float("inf")
        max_spd = 0.0
        daemon_s_total = 0.0
        last_reply: Optional[Dict[str, Any]] = None
        dec_log_path = self.remote.session / "decision_watchdog.jsonl"

        while acc_ticks < total_budget:
            rem = total_budget - acc_ticks
            this_chunk = first_chunk_ticks if (acc_ticks == 0 and first_chunk_ticks > 0) else chunk_ticks
            if cautious_left > 0:
                step_ticks = min(this_chunk, cautious_left, rem)
            else:
                step_ticks = min(this_chunk, rem)
            sub_req = dict(request)
            sub_req["max_ticks"] = step_ticks
            sub_req["percept"] = True
            if stall_carry > 0:
                sub_req["init_stall_ticks"] = stall_carry
            if vet_cd_ticks > 0 and vet_cd_kind:
                sub_req["vet_cooldown_ticks"] = vet_cd_ticks
                sub_req["vet_cooldown_kind"] = vet_cd_kind
            if cautious_left > 0:
                if cautious_cap is not None:
                    sub_req["max_speed"] = cautious_cap if user_max_speed is None else min(user_max_speed, cautious_cap)
                cautious_left = max(0, cautious_left - step_ticks)
                if cautious_left == 0:
                    cautious_cap = None
            reply, head = self._remote_call(sub_req)
            daemon_s_total += float(head.get("daemon_s") or 0.0)
            last_reply = reply
            if reply is None or not reply.get("ok"):
                break
            res = reply.get("result") or {}
            tc = res.get("tfv6_cruise") or {}
            dticks = int(res.get("ticks_advanced") or 0)
            acc_ticks += dticks
            acc_replans += int(tc.get("replan_calls") or 0)
            acc_ttc_brake += int(tc.get("ttc_brake_ticks") or 0)
            acc_curv_cap += int(tc.get("curvature_cap_ticks") or 0)
            stall_carry = int(tc.get("cruise_stall_ticks") or 0)
            vet_cd_ticks = max(0, vet_cd_ticks - dticks)
            if vet_cd_ticks == 0:
                vet_cd_kind = ""
            if tc.get("min_speed_mps") is not None:
                min_spd = min(min_spd, float(tc["min_speed_mps"]))
            if tc.get("max_speed_mps") is not None:
                max_spd = max(max_spd, float(tc["max_speed_mps"]))

            reason = str(res.get("reason") or "")
            if reason in ("route_end", "shutdown"):
                break
            is_soft_vet = reason in _SOFT_VET_REASONS
            if reason.startswith("tfv6_guard:") and not is_soft_vet:
                break
            if not is_soft_vet and acc_ticks >= total_budget:
                break

            frames_dir_s = reply.get("frames_dir")
            front_jpg, back_jpg, extra_imgs = _read_decision_images(Path(frames_dir_s)) if frames_dir_s else (None, None, [])
            if front_jpg is None:
                if is_soft_vet:
                    break
                continue

            obs = reply.get("observe") or {}
            st_d = reply.get("status") or {}
            ego_st = obs.get("ego") or obs.get("ego_status") or {}
            spd_now = float(ego_st.get("speed_mps") if ego_st.get("speed_mps") is not None else (st_d.get("speed_mps") or 0.0))
            nav = obs.get("nav") or {}
            # Project System-1's planned trajectory + vehicle body edges (±half_width_m) onto CAM_FRONT
            # so System 1.5 can directly see curb-clipping, median encroachment, or lane violations.
            has_plan_overlay = False
            front_label = "FRONT (CAM_FRONT)"
            planned_wps = tc.get("planned_waypoints_ego") or []
            if frames_dir_s and planned_wps:
                ov_jpg = tfv6_guard.render_s1_plan_overlay(
                    Path(frames_dir_s),
                    planned_wps,
                    half_width_m=float(tc.get("ego_half_width_m") or 0.96),
                    route_points_ego=nav.get("route_points_ego"),
                )
                if ov_jpg is not None:
                    front_jpg = ov_jpg
                    has_plan_overlay = True
                    front_label = "FRONT (CAM_FRONT WITH CYAN S1 AUTOPILOT TRAJECTORY RIBBON)"
            telem: Dict[str, Any] = {
                "speed_mps": round(spd_now, 2),
                "nav_command": "LANEFOLLOW",
                "tfv6_target_speed_mps": round(float(tc.get("last_target_speed_mps") or 0.0), 2),
            }
            if stall_carry > 0:
                step_hz = 10.0 if self.benchmark == "alpasim" else 20.0
                telem["stall_s"] = round(stall_carry / step_hz, 2)
            if nav.get("lateral_offset_m") is not None:
                telem["lateral_offset_m"] = round(float(nav["lateral_offset_m"]), 2)
            if tc.get("bev_offroad_m") is not None:
                telem["bev_offroad_m"] = round(float(tc["bev_offroad_m"]), 2)
            if tc.get("planned_turn_deg") is not None:
                telem["planned_turn_deg"] = round(float(tc["planned_turn_deg"]), 1)
            rear_cl = tc.get("rear_closing")
            if not isinstance(rear_cl, dict) and self.map_layer is not None:
                rt = getattr(self.map_layer.builder, "rear_tracker", None)
                if rt is not None and hasattr(rt, "latest_closing"):
                    sim_t = float(obs.get("sim_time") if obs.get("sim_time") is not None else (st_d.get("sim_time") or 0.0))
                    cand = rt.latest_closing(sim_t)
                    if isinstance(cand, dict) and cand.get("gap_m") is not None:
                        rear_cl = cand
            if isinstance(rear_cl, dict) and rear_cl.get("gap_m") is not None:
                telem["rear_closing"] = rear_cl
            if is_soft_vet and tc.get("trigger_detail"):
                telem["uncertain_trigger"] = f"{tc.get('trigger', reason)}: {tc['trigger_detail']}"

            try:
                dresp = tfv6_guard.request_decision(
                    self.decision_addr, front_jpg, back_jpg, telem, extra_images=extra_imgs,
                    resolution="medium" if has_plan_overlay else "low",
                    rear_resolution="low",
                    front_label=front_label,
                    timeout=50.0,
                )
            except Exception as exc:
                if is_soft_vet:
                    tc["trigger_detail"] = f"{tc.get('trigger_detail', '')} (decision_err={type(exc).__name__})"
                    break
                continue

            acc_dec_calls += 1
            action = str(dresp.get("action", "keep"))
            d_detail = str(dresp.get("detail", ""))
            try:
                with dec_log_path.open("a") as df:
                    df.write(json.dumps({
                        "step": obs.get("step"),
                        "ticks_acc": acc_ticks,
                        "soft_vet": reason if is_soft_vet else None,
                        "has_plan_overlay": has_plan_overlay,
                        "telemetry": telem,
                        "action": action,
                        "trigger": dresp.get("trigger", ""),
                        "detail": d_detail,
                        "reason": dresp.get("reason", ""),
                        "latency_ms": dresp.get("latency_ms"),
                        "usage": dresp.get("usage"),
                        "backend": dresp.get("backend"),
                        "model": dresp.get("model"),
                    }) + "\n")
            except OSError:
                pass

            def _save_s1_overlay() -> None:
                if not (has_plan_overlay and frames_dir_s and front_jpg):
                    return
                try:
                    (Path(frames_dir_s) / "s1_plan_overlay.jpg").write_bytes(front_jpg)
                    if isinstance(reply.get("files"), list) and "s1_plan_overlay.jpg" not in reply["files"]:
                        reply["files"].append("s1_plan_overlay.jpg")
                except OSError:
                    pass

            if action == "wake":
                _save_s1_overlay()
                res["reason"] = "tfv6_guard:decision_wake"
                tc["trigger"] = "decision_wake"
                tc["trigger_detail"] = (
                    f"{d_detail} [vetted {tc.get('trigger_detail', '')}]" if is_soft_vet else d_detail
                )
                if dresp.get("reason"):
                    tc["trigger_detail"] += f" ({dresp['reason']})"
                if has_plan_overlay:
                    tc["trigger_detail"] += " [inspect s1_plan_overlay.jpg]"
                break
            if action == "cautious":
                acc_caut_hits += 1
                consec_cautious += 1
                if cautious_esc > 0 and consec_cautious >= cautious_esc:
                    _save_s1_overlay()
                    res["reason"] = "tfv6_guard:decision_wake"
                    tc["trigger"] = "decision_wake"
                    tc["trigger_detail"] = f"persistent cautious corridor ({consec_cautious} consecutive): {d_detail}"
                    if dresp.get("reason"):
                        tc["trigger_detail"] += f" ({dresp['reason']})"
                    if has_plan_overlay:
                        tc["trigger_detail"] += " [inspect s1_plan_overlay.jpg]"
                    break
                cautious_left = max(cautious_left, int(gcfg.get("cautious_hold_ticks", 20)))
                # Apply relative speed moderation (never slam a 20 m/s highway to 8.5 m/s or brake into rear traffic).
                if isinstance(rear_cl, dict) and rear_cl.get("gap_m") is not None:
                    cautious_cap = None
                else:
                    ref_spd = max(spd_now, float(tc.get("last_target_speed_mps") or 0.0))
                    cautious_cap = tfv6_guard.apply_cautious_cap(ref_spd, gcfg) if ref_spd > 0.5 else None
                if is_soft_vet:
                    acc_suppressed += 1
            else:
                consec_cautious = 0
                cautious_cap = None
                if is_soft_vet:
                    acc_suppressed += 1
            if is_soft_vet:
                vet_cd_kind = reason.split(":", 1)[-1]
                vet_cd_ticks = (
                    int(gcfg.get("sharp_turn_cooldown_ticks", 40))
                    if vet_cd_kind in ("vet_sharp_turn", "vet_off_route")
                    else 20
                )

        if last_reply is not None and last_reply.get("ok") and isinstance(last_reply.get("result"), dict):
            res = last_reply["result"]
            res["ticks_advanced"] = acc_ticks
            tc = res.get("tfv6_cruise")
            if isinstance(tc, dict):
                tc["replan_calls"] = acc_replans
                tc["decision_calls"] = acc_dec_calls
                tc["decision_cautious_hits"] = acc_caut_hits
                tc["decision_suppressed_uncertain"] = acc_suppressed
                tc["ttc_brake_ticks"] = acc_ttc_brake
                tc["curvature_cap_ticks"] = acc_curv_cap
                if min_spd < float("inf"):
                    tc["min_speed_mps"] = round(min_spd, 2)
                tc["max_speed_mps"] = round(max_spd, 2)
        return last_reply, round(daemon_s_total, 3)

    def ask(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.map_layer is not None:
            refused = self.map_layer.before_ask(request)
            if refused is not None:
                return refused
        t0 = time.monotonic()
        cmd = str(request.get("cmd") or "")
        use_dec_relay = (
            cmd in ("tfv6_cruise", "flexfuser_cruise")
            and bool(self.decision_addr)
            and self.guard_mode == "decision"
            and not bool(request.get("pure", False))
        )
        if use_dec_relay:
            reply, daemon_s = self._cruise_with_decision_relay(request)
        else:
            reply, head = self._remote_call(request)
            daemon_s = head.get("daemon_s")
        map_s = 0.0
        if self.map_layer is not None:
            reply, map_s = self.map_layer.after_ask(request, reply)
        total = time.monotonic() - t0
        row: Dict[str, Any] = {"n": self.count, "cmd": request.get("cmd"), "total_s": round(total, 3),
                               "daemon_s": daemon_s, "retries": self.remote.retries}
        if map_s:
            row["map_s"] = map_s
        self.log.write(json.dumps(row) + "\n")
        self.log.flush()
        return reply

    def client(self, conn: socket.socket) -> None:
        with conn, conn.makefile("r") as lines:
            for line in lines:
                with self.lock:
                    if self.over.is_set():
                        return
                    try:
                        reply = self.ask(json.loads(line))
                    except json.JSONDecodeError as e:
                        reply = {"ok": False, "error": f"bad JSON: {e}"}
                    except Exception as e:                 # the cluster is gone: say nothing, as a dead daemon would
                        self.error = e
                        self.over.set()
                        return
                    if reply is None:
                        return
                    try:
                        conn.sendall((json.dumps(reply) + "\n").encode())
                    except OSError:
                        return                             # the client left; the advance happened

    def serve(self) -> None:
        self.server.settimeout(0.5)
        while not self.over.is_set():
            try:
                conn, _ = self.server.accept()
            except socket.timeout:
                continue
            conn.settimeout(None)
            threading.Thread(target=self.client, args=(conn,), daemon=True).start()
        self.server.close()
        with self.lock:                                    # the last reply is on its way
            pass
        if self.error is not None:
            raise self.error


def main(argv: List[str]) -> int:
    route, session = argv[0], Path(argv[1]).resolve()
    e = os.environ
    lane, name = int(e.get("HPC_LANE", "0")), e.get("HPC_NAME", session.name)
    if not NAME.match(name):
        raise SystemExit(f"the session's name on the cluster takes letters, digits, _ . - only, not {name!r}")
    pool = e["HPC_POOL"].rstrip("/")
    remote = Remote(ssh_prefix(e["HPC_HOST"], lane), e["HPC_CODE"].rstrip("/"), pool, name, session,
                    python=e.get("HPC_PYTHON", "python3"))
    spec = {"name": name, "route": route, "benchmark": e.get("BENCHMARK", "bench2drive"),
            "env": {k: e[k] for k in PASSED_ON if k in e and e[k] != ""}}
    t0 = time.monotonic()
    remote.run("start", str(lane), name, stdin=json.dumps(spec))
    print(f"[relay] {route} handed to lane {lane} after {time.monotonic() - t0:.0f} s", flush=True)
    up = remote.run("ready", name)
    if up["ready"]:
        print(f"[relay] session ready after {time.monotonic() - t0:.0f} s", flush=True)
        map_layer = RelayMapLayer.from_env(session, e)
        with open(session / "relay.jsonl", "w") as log:
            Relay(
                remote, up["session"], int(e.get("PROBE_PORT", "8790")), log, map_layer=map_layer,
                decision_addr=e.get("REINS_DECISION_ADDR", ""),
                guard_mode=e.get("TFV6_GUARD_MODE", ""),
                benchmark=e.get("BENCHMARK", "bench2drive"),
            ).serve()
    rc = int(remote.run("finish", name)["rc"])
    print(f"[relay] session ended with exit code {rc} after {time.monotonic() - t0:.0f} s, {remote.retries} ssh retries", flush=True)
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
