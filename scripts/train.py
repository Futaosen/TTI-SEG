#!/usr/bin/env python3
"""
Compatibility wrapper for training entrypoint.

Allows `python scripts/train.py` to work regardless of the current
working directory by ensuring the project root is on `sys.path`.
Delegates to `scripts/training/train.py`.
"""

from pathlib import Path
import sys

# Ensure project root (two levels up from this file) is on sys.path
_here = Path(__file__).resolve()
_project_root = _here.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from scripts.training.train import main  # noqa: E402

if __name__ == "__main__":
    main()
