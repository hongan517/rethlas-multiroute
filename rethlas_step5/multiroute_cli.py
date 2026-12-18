"""Explicit offline CLI. Real execution is intentionally not implemented."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .multiroute import GroupStore, MultirouteError, atomic_json, read_json


def _parser():
    parser = argparse.ArgumentParser(prog="hermes-rethlas")
    commands = parser.add_subparsers(dest="command", required=True)
    multiroute = commands.add_parser("multiroute")
    modes = multiroute.add_subparsers(dest="mode", required=True)
    for name in ("plan", "explore"):
        mode = modes.add_parser(name)
        mode.add_argument("--input", required=True)
        mode.add_argument("--work", required=True)
        if name == "explore":
            mode.add_argument("--allow-real", default="false")
    inspect = modes.add_parser("inspect")
    inspect.add_argument("--root", required=True)
    replay = modes.add_parser("replay")
    replay.add_argument("--history-root", required=True)
    replay.add_argument("--output", required=True)
    replay.add_argument("--problem-id", required=True)
    replay.add_argument("--run-id", required=True)
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "multiroute":
        print("disabled: use an explicit offline multiroute command; batch/strict/auto are not rerouted", file=sys.stderr)
        return 2
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        if args.mode == "explore":
            print("disabled: real multiroute explore is not authorized in this delivery", file=sys.stderr)
            return 2
        if args.mode == "plan":
            data = read_json(Path(args.input))
            routes = data.pop("routes", [])
            root = Path(args.work) / "multiroute" / data["problem_id"] / data["group_id"]
            store = GroupStore.create(root, data)
            for route in routes:
                store.add_route(route)
            print(json.dumps({"group_root": str(root), "group_id": data["group_id"], "real_requests": 0}))
            return 0
        if args.mode == "inspect":
            store = GroupStore.open(Path(args.root))
            report = {"group": store.read_group(), "routes": store.routes(), "runs": store.runs(),
                      "candidates": [{"candidate_id": c["candidate_id"], "route_id": c["route_id"], "cycle": c["cycle"]}
                                     for c in store.candidates()],
                      "index": store.read_index(), "real_requests": 0}
            print(json.dumps(report, ensure_ascii=False, sort_keys=True))
            return 0
        if args.mode == "replay":
            from .multiroute_history import replay_run
            history_root = Path(args.history_root).resolve()
            output_path = Path(args.output).resolve()
            if output_path.is_relative_to(history_root):
                raise MultirouteError("replay output must be outside history root")
            report = replay_run(history_root, args.problem_id, args.run_id)
            report["real_requests"] = 0
            atomic_json(Path(args.output), report)
            print(json.dumps({"output": str(args.output), "real_requests": 0}))
            return 0
    except (MultirouteError, OSError, KeyError) as exc:
        print(f"rejected: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
