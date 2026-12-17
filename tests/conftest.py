"""Shared test setup: make the project root and backend importable."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# root last so it ends up first: root utils.py must win over the empty backend/utils package
# (no "already in sys.path" check: `python -m pytest` adds the root further back, behind backend)
for path in (ROOT / "backend", ROOT):
    sys.path.insert(0, str(path))
