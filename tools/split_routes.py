#!/usr/bin/env python3
"""Split a multi-route leaderboard XML into one file per route.

    python tools/split_routes.py IN.xml OUT_DIR            # writes OUT_DIR/route_<id>.xml
    python tools/split_routes.py IN.xml --list             # print id, town, scenario types

One evaluator process drives one route file, so probe sessions take single-route XMLs. Stdlib only.
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional


def _validate_route_id(rid: Optional[str]) -> str:
    if rid is None or not rid.strip():
        raise ValueError("route is missing a non-empty 'id' attribute")
    if "/" in rid or "\\" in rid or ".." in rid or "\x00" in rid:
        raise ValueError(f"invalid route id {rid!r}: must not contain path separators or '..'")
    return rid


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("routes_xml", type=Path)
    ap.add_argument("out_dir", type=Path, nargs="?")
    ap.add_argument("--list", action="store_true", help="list routes instead of writing files")
    args = ap.parse_args(argv)

    root = ET.parse(args.routes_xml).getroot()
    routes = root.findall("route")
    if args.list:
        for r in routes:
            scen = r.find("scenarios")
            types = [t for s in scen if (t := s.get("type"))] if scen is not None else []
            print(f"{r.get('id')}\t{r.get('town')}\t{','.join(types)}")
        return 0
    if args.out_dir is None:
        ap.error("out_dir is required unless --list")

    seen: set[str] = set()
    validated: list[tuple[str, ET.Element]] = []
    for r in routes:
        try:
            rid = _validate_route_id(r.get("id"))
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        if rid in seen:
            print(f"ERROR: duplicate route id {rid!r} in {args.routes_xml}", file=sys.stderr)
            return 1
        seen.add(rid)
        validated.append((rid, r))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_root = args.out_dir.resolve()
    for rid, r in validated:
        path = (args.out_dir / f"route_{rid}.xml").resolve()
        if path.parent != out_root:
            print(f"ERROR: route id {rid!r} escapes output directory", file=sys.stderr)
            return 1
        out = ET.Element("routes")
        out.append(r)
        ET.ElementTree(out).write(path, encoding="utf-8", xml_declaration=True)
    print(f"wrote {len(validated)} route file(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
