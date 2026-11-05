"""Console-script dispatcher (registered as ``nfm-mi`` in pyproject).

Lets users run ``nfm-mi train --config ...`` etc. without juggling
``python scripts/*.py``. Thin wrapper around the same scripts.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Dict


_COMMANDS: Dict[str, str] = {
    "train":       "scripts.run_grid",
    "ablate":      "scripts.run_ablation",
    "splits":      "scripts.materialize_splits",
}


def main() -> None:
    p = argparse.ArgumentParser(prog="nfm-mi", description="PolarBERT-MI CLI.")
    p.add_argument("command", choices=list(_COMMANDS), help="Subcommand.")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="Args forwarded to the subcommand.")
    args = p.parse_args()

    module = importlib.import_module(_COMMANDS[args.command])
    sys.argv = [args.command, *args.rest]
    module.main()
