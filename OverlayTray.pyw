"""Silent Windows System Tray launcher for Overlay Assistant (no console window)."""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from app import main

if __name__ == "__main__":
    sys.exit(main())
