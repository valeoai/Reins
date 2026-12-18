"""Benchmark-agnostic driving safety question suite and routing policy for System 1.5.

Questions target general real-world capabilities where a closed-loop end-to-end autopilot
(like TransFuser v6) needs semantic escalation to a reasoning VLM (System 2):
- emergency vehicles requiring yielding (front or rear),
- out-of-distribution obstacles on or beside the driving lane,
- physically blocked lanes requiring an adjacent/opposing-lane overtake,
- traffic/detour/work-zone signs or text requiring semantic reading,
- high-conflict unprotected turns or merges, and
- a 3-way routing choice (keep_autopilot / cautious_autopilot / wake_system2).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from reins.decision.base import DecisionAnswer, QuestionSpec

DRIVING_WATCHDOG_QUESTIONS: Dict[str, QuestionSpec] = {
    "emergency_vehicle": QuestionSpec(
        kind="bool",
        instructions=(
            "Is an emergency vehicle (ambulance, police car, or fire truck with flashing lights "
            "or markings) visible in either the FRONT or REAR camera image that requires yielding?"
        ),
    ),
    "ood_obstacle": QuestionSpec(
        kind="bool",
        instructions=(
            "Is there an unusual or out-of-distribution obstacle on or immediately beside our "
            "driving lane (such as an animal, fallen tree, hay bales, wall, open car door, "
            "unfamiliar prop, or road debris) that a standard car-trained autopilot could misclassify?"
        ),
    ),
    "lane_blocked": QuestionSpec(
        kind="bool",
        instructions=(
            "Is our driving lane physically blocked ahead by a stationary obstacle, accident, "
            "construction zone, or double-parked vehicle such that we must cross into an adjacent "
            "or opposing lane to pass?"
        ),
    ),
    "readable_sign_or_text": QuestionSpec(
        kind="bool",
        instructions=(
            "Is there a traffic sign, electronic message board, construction/detour sign, or "
            "lane-control text ahead whose wording or symbol carries an instruction requiring "
            "reading or semantic comprehension (beyond standard traffic lights and stop signs)?"
        ),
    ),
    "high_conflict_merge": QuestionSpec(
        kind="bool",
        instructions=(
            "Are we actively entering an unprotected turn, lane merge, or intersection where "
            "fast oncoming or cross traffic creates a tight, high-risk gap-timing conflict?"
        ),
    ),
    "routing_action": QuestionSpec(
        kind="choice",
        instructions="Choose the best driving-system mode for this scene.",
        criteria={
            "keep_autopilot": (
                "Routine lane/car following, open road, normal traffic light/stop sign, or "
                "benign traffic where closed-loop autopilot is safe at normal speed."
            ),
            "cautious_autopilot": (
                "Tight corridor, parked cars, construction cones, or pedestrians nearby where "
                "closed-loop autopilot can stay in control safely at a reduced speed cap (~5 m/s)."
            ),
            "wake_system2": (
                "Genuine exception requiring high-level reasoning: yield to an emergency vehicle, "
                "navigate an unusual/OOD obstacle or animal, overtake a blocked lane, read a "
                "semantic/detour sign, or resolve a high-conflict unprotected turn/merge."
            ),
        },
    ),
}

DEFAULT_ROUTING_THRESHOLDS: Dict[str, float] = {
    "emergency_vehicle": 0.35,
    "ood_obstacle": 0.45,
    "lane_blocked": 0.55,
    "readable_sign_or_text": 0.55,
    "high_conflict_merge": 0.60,
    "wake_system2": 0.55,
    "cautious_autopilot": 0.45,
    "cautious_merge": 0.35,
    "cautious_blocked": 0.30,
}


def format_telemetry(telemetry: Mapping[str, Any]) -> str:
    """Format compact, deterministic telemetry prefix for the shared decision context."""
    parts = []
    if telemetry.get("speed_mps") is not None:
        parts.append(f"ego_speed={float(telemetry['speed_mps']):.1f}m/s")
    if telemetry.get("nav_command"):
        parts.append(f"nav={telemetry['nav_command']}")
    if telemetry.get("tfv6_target_speed_mps") is not None:
        parts.append(f"autopilot_target={float(telemetry['tfv6_target_speed_mps']):.1f}m/s")
    if telemetry.get("tfv6_member_speeds_mps"):
        ms = [round(float(v), 1) for v in telemetry["tfv6_member_speeds_mps"]]
        parts.append(f"ensemble_speeds={ms}")
    if telemetry.get("uncertain_trigger"):
        parts.append(f"ensemble_note={telemetry['uncertain_trigger']}")
    if telemetry.get("stall_s") is not None and float(telemetry["stall_s"]) > 0.5:
        parts.append(f"stopped_for={float(telemetry['stall_s']):.1f}s")
    header = ", ".join(parts) if parts else "routine cruise"
    return f"Driving watchdog telemetry: {header}."


def _bool_p(answers: Mapping[str, DecisionAnswer], key: str) -> float:
    ans = answers.get(key)
    return float(ans.probability) if ans is not None else 0.0


def evaluate_routing_policy(
    answers: Mapping[str, DecisionAnswer],
    thresholds: Optional[Mapping[str, float]] = None,
) -> Tuple[str, str, str]:
    """Map calibrated System-1.5 answers to ``(action, trigger_name, detail)``.

    ``action`` is one of ``"keep"``, ``"cautious"``, or ``"wake"``.
    """
    th = dict(DEFAULT_ROUTING_THRESHOLDS)
    if thresholds:
        for k, v in thresholds.items():
            th[k] = float(v)

    p_emg = _bool_p(answers, "emergency_vehicle")
    p_ood = _bool_p(answers, "ood_obstacle")
    p_blk = _bool_p(answers, "lane_blocked")
    p_txt = _bool_p(answers, "readable_sign_or_text")
    p_mrg = _bool_p(answers, "high_conflict_merge")

    ra = answers.get("routing_action")
    ra_probs = ra.probabilities if ra is not None else {}
    p_wake = float(ra_probs.get("wake_system2", 0.0))
    p_caut = float(ra_probs.get("cautious_autopilot", 0.0))
    p_keep = float(ra_probs.get("keep_autopilot", 0.0))

    wake_reasons = []
    if p_emg >= th["emergency_vehicle"]:
        wake_reasons.append(f"emergency_vehicle={p_emg:.2f}")
    if p_ood >= th["ood_obstacle"]:
        wake_reasons.append(f"ood_obstacle={p_ood:.2f}")
    if p_blk >= th["lane_blocked"]:
        wake_reasons.append(f"lane_blocked={p_blk:.2f}")
    if p_txt >= th["readable_sign_or_text"]:
        wake_reasons.append(f"readable_sign_or_text={p_txt:.2f}")
    if p_mrg >= th["high_conflict_merge"]:
        wake_reasons.append(f"high_conflict_merge={p_mrg:.2f}")
    if (ra is not None and ra.value == "wake_system2" and p_wake >= th["wake_system2"]) or p_wake >= max(th["wake_system2"], 0.65):
        wake_reasons.append(f"routing=wake_system2({p_wake:.2f})")

    if wake_reasons:
        return "wake", "decision_wake", ", ".join(wake_reasons)

    caut_reasons = []
    if p_caut >= th["cautious_autopilot"] and p_caut >= p_keep:
        caut_reasons.append(f"routing=cautious({p_caut:.2f})")
    if p_mrg >= th["cautious_merge"]:
        caut_reasons.append(f"merge={p_mrg:.2f}")
    if p_blk >= th["cautious_blocked"]:
        caut_reasons.append(f"blocked={p_blk:.2f}")
    if caut_reasons:
        return "cautious", "decision_cautious", ", ".join(caut_reasons)

    return "keep", "", f"keep={p_keep:.2f} caut={p_caut:.2f} wake={p_wake:.2f}"
