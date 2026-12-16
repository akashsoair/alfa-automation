#!/usr/bin/env python3
"""CLI: extract BodyCam interior fields from experiment video (1 frame every 2 seconds)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alfa_automation.vision.body_cam_interior import main

if __name__ == "__main__":
    main()
