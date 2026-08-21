#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main() -> int:
    from src.preflight import main as preflight_main

    return preflight_main()


if __name__ == "__main__":
    raise SystemExit(main())
