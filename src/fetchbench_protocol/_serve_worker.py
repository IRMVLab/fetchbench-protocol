"""Clean OS subprocess entrypoint: `python -m fetchbench_protocol._serve_worker pkg.mod:Factory /tmp/x.sock`."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys

from fetchbench_protocol.planner import Planner, RpcServer


def _load_planner(spec: str) -> Planner:
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr_name)
    inst = obj() if callable(obj) and not isinstance(obj, Planner) else obj
    if not isinstance(inst, Planner):
        raise TypeError(f"{spec!r} did not resolve to a fetchbench_protocol.Planner instance")
    return inst


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m fetchbench_protocol._serve_worker <module:attr> <unix_socket_path>")
    planner = _load_planner(sys.argv[1])
    srv = RpcServer(planner, unix_socket=Path(sys.argv[2]), serialize_planning=True)
    srv.start(background=False)


if __name__ == "__main__":
    main()
