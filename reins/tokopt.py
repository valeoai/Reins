"""Token-efficiency levers for map-first sessions, controlled by REINS_TOKOPT.

When REINS_TOKOPT is unset or empty, every lever is off (exact baseline behavior; paper configs
cam/depseg/bev/gt are always untouched).

Presets:
  A  = codex_yield, compact_docs, delta_save, lean_probe
  B  = A + attach, draft_fastpath, compact_map
  C  = B + autocompact (uses REINS_AUTOCOMPACT if set, else 80000)
  D1 = B + selective_cams
  D2 = B + adaptive_bursts
  E  = B + max_context (uses REINS_MAX_CONTEXT if set, else 90000) + direct_read

Individual levers may also be passed comma-separated, e.g.:
  REINS_TOKOPT=codex_yield,attach,compact_map
  REINS_TOKOPT=B,autocompact=100000
  REINS_TOKOPT=B,max_context=90000,direct_read
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

ALL_LEVERS = frozenset({
    "codex_yield",
    "compact_docs",
    "delta_save",
    "lean_probe",
    "attach",
    "draft_fastpath",
    "compact_map",
    "autocompact",
    "selective_cams",
    "adaptive_bursts",
    "max_context",
    "direct_read",
    "auto_plan",
    "code_mode",
})

PRESETS = {
    "A": ("codex_yield", "compact_docs", "delta_save", "lean_probe"),
    "B": ("codex_yield", "compact_docs", "delta_save", "lean_probe", "attach", "draft_fastpath", "compact_map"),
    "C": ("codex_yield", "compact_docs", "delta_save", "lean_probe", "attach", "draft_fastpath", "compact_map", "autocompact"),
    "D1": ("codex_yield", "compact_docs", "delta_save", "lean_probe", "attach", "draft_fastpath", "compact_map", "selective_cams"),
    "D2": ("codex_yield", "compact_docs", "delta_save", "lean_probe", "attach", "draft_fastpath", "compact_map", "adaptive_bursts"),
    "E": ("codex_yield", "compact_docs", "delta_save", "lean_probe", "attach", "draft_fastpath", "compact_map", "max_context", "direct_read"),
}

DEFAULT_AUTOCOMPACT_TOKENS = 80_000
DEFAULT_MAX_CONTEXT_TOKENS = 90_000
DEFAULT_CODEX_YIELD_MS = 180_000
MAX_HOLD_TICKS = 100


@dataclass(frozen=True)
class TokOpt:
    spec: str = ""
    codex_yield: bool = False
    compact_docs: bool = False
    delta_save: bool = False
    lean_probe: bool = False
    attach: bool = False
    draft_fastpath: bool = False
    compact_map: bool = False
    autocompact_limit: int = 0
    selective_cams: bool = False
    adaptive_bursts: bool = False
    max_context_tokens: int = 0
    direct_read: bool = False
    auto_plan: bool = False
    code_mode: bool = False

    @property
    def active(self) -> bool:
        return bool(self.spec) or self.autocompact_limit > 0 or self.max_context_tokens > 0


def _parse_pos_int(val: str, name: str) -> int:
    try:
        n = int(str(val).strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {val!r}") from exc
    if n <= 0:
        raise ValueError(f"{name} must be > 0, got {n}")
    return n


def parse(environ: Optional[Mapping[str, str]] = None) -> TokOpt:
    """Resolve token-efficiency settings from REINS_TOKOPT (and REINS_AUTOCOMPACT / REINS_MAX_CONTEXT)."""
    env = os.environ if environ is None else environ
    raw = (env.get("REINS_TOKOPT") or "").strip()
    ac_env = (env.get("REINS_AUTOCOMPACT") or "").strip()
    ac_limit = _parse_pos_int(ac_env, "REINS_AUTOCOMPACT") if ac_env else 0
    mc_env = (env.get("REINS_MAX_CONTEXT") or "").strip()
    mc_limit = _parse_pos_int(mc_env, "REINS_MAX_CONTEXT") if mc_env else 0

    enabled = set()
    if raw:
        for tok in (p.strip() for p in raw.split(",") if p.strip()):
            if "=" in tok:
                k, v = tok.split("=", 1)
                k, v = k.strip().lower(), v.strip()
                if k == "autocompact":
                    ac_limit = _parse_pos_int(v, "autocompact")
                    enabled.add("autocompact")
                elif k == "max_context":
                    mc_limit = _parse_pos_int(v, "max_context")
                    enabled.add("max_context")
                else:
                    raise ValueError(f"unknown REINS_TOKOPT key=value {tok!r}")
                continue
            upper = tok.upper()
            if upper in PRESETS:
                enabled.update(PRESETS[upper])
                continue
            low = tok.lower()
            if low in ALL_LEVERS:
                enabled.add(low)
                continue
            raise ValueError(f"unknown REINS_TOKOPT token {tok!r} (presets: {sorted(PRESETS)}, levers: {sorted(ALL_LEVERS)})")

    if "autocompact" in enabled and ac_limit == 0:
        ac_limit = DEFAULT_AUTOCOMPACT_TOKENS
    if "max_context" in enabled and mc_limit == 0:
        mc_limit = DEFAULT_MAX_CONTEXT_TOKENS

    return TokOpt(
        spec=raw,
        codex_yield="codex_yield" in enabled,
        compact_docs="compact_docs" in enabled,
        delta_save="delta_save" in enabled,
        lean_probe="lean_probe" in enabled,
        attach="attach" in enabled,
        draft_fastpath="draft_fastpath" in enabled,
        compact_map="compact_map" in enabled,
        autocompact_limit=ac_limit,
        selective_cams="selective_cams" in enabled,
        adaptive_bursts="adaptive_bursts" in enabled,
        max_context_tokens=mc_limit,
        direct_read="direct_read" in enabled,
        auto_plan="auto_plan" in enabled,
        code_mode="code_mode" in enabled,
    )
