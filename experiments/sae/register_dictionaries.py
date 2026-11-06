#!/usr/bin/env python
"""Register trained dictionary (SAE) checkpoints in ``$NFM_ARTIFACT_ROOT`` so the analysis configs find them.

The analysis configs refer to SAEs by filename only, e.g.
``${NFM_ARTIFACT_ROOT}/sae/layer8_seed1.pt``. Training writes checkpoints with
these names into per-run directories; this script links (or copies) them into
``$NFM_ARTIFACT_ROOT``.

    python -m experiments.sae.register_dictionaries reference_dictionary/sae_layer8_seed1_*.pt
    python -m experiments.sae.register_dictionaries dictionary_seeds/seed_*/sae_*.pt
    python -m experiments.sae.register_dictionaries --copy per_layer_dictionaries/layer_*/sae_*.pt

Several training runs produce identically named files (the reference configuration
also appears in the grids), so existing entries are never overwritten unless
``--force`` is given. Register the dedicated run first (``reference_dictionary`` for the
reference dictionary: expansion 4, k=16, seed 1).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


def default_sae_dir() -> Path:
    return Path(os.environ.get("NFM_ARTIFACT_ROOT", ".")) / "reproduced" / "sae"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", type=Path, help="SAE .pt files to register.")
    p.add_argument("--sae-dir", type=Path, default=default_sae_dir(),
                   help="Destination (default: $NFM_ARTIFACT_ROOT/reproduced/sae).")
    p.add_argument("--copy", action="store_true", help="Copy instead of symlinking.")
    p.add_argument("--force", action="store_true", help="Replace existing entries.")
    args = p.parse_args()

    args.sae_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for src in args.checkpoints:
        if not src.is_file() or src.suffix != ".pt":
            print(f"[skip] not a .pt file: {src}", file=sys.stderr)
            failed = True
            continue
        dst = args.sae_dir / src.name
        if dst.exists() or dst.is_symlink():
            if not args.force:
                print(f"[keep] {dst} already exists (use --force to replace)")
                continue
            dst.unlink()
        if args.copy:
            shutil.copy2(src, dst)
        else:
            dst.symlink_to(src.resolve())
        print(f"[ok]   {dst} -> {src}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
