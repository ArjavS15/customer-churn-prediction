"""Pytest configuration.

Adds the project root to ``sys.path`` so that ``src`` and ``app`` are importable
from every test module without per-file boilerplate.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
