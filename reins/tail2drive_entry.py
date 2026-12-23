"""Leaderboard entry point for Tail2Drive sessions under Reins.

    python -u -m reins.tail2drive_entry <leaderboard_evaluator.py> [evaluator args...]

Chains onto Tail2Drive's own ``gates/lb_entry.py`` so every CARLA 1.0 / Town_C / Eixample fix and
the ``CORNER_SCORE_TRACE=1`` writer apply unchanged, and adds one hook: after
``ScenarioManager.load_scenario`` runs, call ``agent.set_scenario(scenario)`` (as Reins'
Bench2Drive patch does) so ``score_events.jsonl`` and privileged extras work on Tail2Drive too.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def patch_scenario_manager(mod) -> None:
    """Wrap ``ScenarioManager.load_scenario`` to pass the loaded scenario to Reins' ProbeAgent."""
    cls = getattr(mod, "ScenarioManager", None)
    if cls is None:
        return
    orig = getattr(cls, "load_scenario", None)
    if orig is None or getattr(orig, "_reins_set_scenario_patched", False):
        return

    def load_scenario(self, scenario, agent, *args, **kwargs):
        result = orig(self, scenario, agent, *args, **kwargs)
        target = getattr(agent, "_agent", agent)
        setter = getattr(target, "set_scenario", None)
        if callable(setter):
            setter(scenario)
        return result

    load_scenario._reins_set_scenario_patched = True  # type: ignore[attr-defined]
    cls.load_scenario = load_scenario


def install(t2d_root: str | Path) -> None:
    """Install Tail2Drive's ``lb_entry`` import patches plus Reins' ``set_scenario`` hook."""
    gates_dir = str(Path(t2d_root).resolve() / "gates")
    if gates_dir not in sys.path:
        sys.path.insert(0, gates_dir)
    import lb_entry  # type: ignore[import-not-found]

    manager_key = "leaderboard.scenarios.scenario_manager"
    orig_patch = lb_entry._PATCHES[manager_key]
    if not getattr(orig_patch, "_reins_chained", False):
        def _chained(mod):
            orig_patch(mod)
            patch_scenario_manager(mod)

        _chained._reins_chained = True  # type: ignore[attr-defined]
        lb_entry._PATCHES[manager_key] = _chained

    lb_entry.install()


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        raise SystemExit("usage: python -m reins.tail2drive_entry <leaderboard_evaluator.py> [args...]")
    t2d_root = os.environ.get("TAIL2DRIVE_ROOT")
    if not t2d_root:
        raise SystemExit("TAIL2DRIVE_ROOT must be set to the Tail2Drive checkout")
    evaluator = os.path.abspath(args[0])
    install(t2d_root)
    sys.argv = [evaluator, *args[1:]]
    sys.path[0] = os.path.dirname(evaluator)
    runpy.run_path(evaluator, run_name="__main__")


if __name__ == "__main__":
    main()
