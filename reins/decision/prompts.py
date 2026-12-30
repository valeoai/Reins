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
            "Is an active emergency vehicle (ambulance, police car, or fire truck with visible "
            "flashing lights or emergency markings) actively approaching on the roadway in either "
            "the FRONT or REAR camera image such that we must yield? (Answer FALSE for ordinary "
            "vans, buses, trucks, or distant parked vehicles not obstructing or approaching our lane.)"
        ),
    ),
    "ood_obstacle": QuestionSpec(
        kind="bool",
        instructions=(
            "Is there an unusual or out-of-distribution obstacle directly ON or encroaching into "
            "the roadway/driving lane ahead (or an animal or living hazard immediately beside our "
            "lane that could enter the road — such as an animal, fallen tree, hay bales, wall, open "
            "car door, unfamiliar prop, or road debris) that a standard car-trained autopilot could "
            "misclassify? (Answer FALSE for inanimate roadside furniture, vending machines, cardboard "
            "boxes, trash bins, storefronts, streetlights, or signs completely off the roadway on the sidewalk.)"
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
            "Is there an unusual, actionable text sign, electronic message board, construction/detour "
            "notice, or road-closed/lane-control sign ahead whose wording requires semantic reading "
            "to override normal driving? (Answer FALSE for routine speed limit, street name, stop, "
            "yield, or standard directional signs.)"
        ),
    ),
    "high_conflict_merge": QuestionSpec(
        kind="bool",
        instructions=(
            "Are we actively entering an extreme, high-conflict unprotected turn or merge where "
            "fast oncoming or cross traffic poses an imminent collision risk that normal gap-following "
            "cannot handle?"
        ),
    ),
    "routing_action": QuestionSpec(
        kind="choice",
        instructions="Choose the best driving-system mode for this scene.",
        criteria={
            "keep_autopilot": (
                "Routine lane/car following, open road, normal highway driving, standard turns/merges, "
                "traffic lights, stop signs, or normal urban traffic where the 20 Hz closed-loop "
                "autopilot is safe at normal speed."
            ),
            "cautious_autopilot": (
                "Tight corridor with close pedestrians, parked cars with open doors or occluded edges, "
                "or construction cones immediately beside our lane where mildly moderating autopilot "
                "speed improves safety."
            ),
            "wake_system2": (
                "ONLY a true exception the closed-loop autopilot cannot resolve on its own: "
                "yielding to an emergency vehicle, navigating an unusual/OOD obstacle or animal, "
                "overtaking a physically blocked lane into opposing traffic, reading a road-closed/"
                "detour message board, a pedestrian or cyclist actively crossing or stepping into our "
                "crosswalk/lane near the cyan ribbon (do NOT downgrade an active crosswalk/lane conflict "
                "to cautious_autopilot), or imminent curb-clipping/off-road trajectory or wrong-fork "
                "corridor drift where the autopilot is leaving the drivable road or route corridor "
                "(including whenever the FRONT image's CYAN RIBBON showing the autopilot's planned "
                "vehicle edges crosses a curb, raised median, sidewalk, grass, oncoming lane divider, "
                "or clips a vehicle/obstacle). Do NOT wake for routine turns, merges, or normal traffic "
                "where the cyan ribbon stays cleanly inside the drivable lane; on multi-lane highways, "
                "never wake to chase yellow route X markers sitting off-road on a shoulder/grass outside "
                "a solid white edge line while the cyan ribbon stays centered in the travel lane; and do "
                "NOT wake for a future intersection turn whose yellow X markers are still >20 m ahead "
                "while the cyan ribbon cleanly follows the lane or lead car."
            ),
        },
    ),
}

DEFAULT_ROUTING_THRESHOLDS: Dict[str, float] = {
    "emergency_vehicle": 0.60,
    "ood_obstacle": 0.65,
    "lane_blocked": 0.75,
    "readable_sign_or_text": 0.85,
    "high_conflict_merge": 0.92,
    "wake_system2": 0.75,
    "cautious_autopilot": 0.65,
    "cautious_merge": 0.70,
    "cautious_blocked": 0.55,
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
    if telemetry.get("lateral_offset_m") is not None:
        parts.append(f"corridor_lat={float(telemetry['lateral_offset_m']):+.2f}m")
    if telemetry.get("bev_offroad_m") is not None:
        parts.append(f"bev_offroad_at={float(telemetry['bev_offroad_m']):.1f}m")
    if telemetry.get("planned_turn_deg") is not None and float(telemetry["planned_turn_deg"]) >= 15.0:
        parts.append(f"planned_turn={float(telemetry['planned_turn_deg']):.0f}deg")
    rc = telemetry.get("rear_closing")
    if isinstance(rc, dict) and rc.get("gap_m") is not None:
        left_part = f",left:{float(rc['left_m']):+.1f}m" if rc.get("left_m") is not None and abs(float(rc["left_m"])) >= 1.2 else ""
        if rc.get("closing_mps") is not None:
            parts.append(
                f"rear_closing=gap:{float(rc['gap_m']):.1f}m,closing:+{float(rc['closing_mps']):.1f}m/s{left_part}"
            )
        else:
            parts.append(f"rear_vehicle=gap:{float(rc['gap_m']):.1f}m{left_part}")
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
