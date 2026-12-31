"""
Thin CLI wrapper for the enrollment review/correction panel.

Run with no arguments and use the panel's own "Open project...", "Load
existing take...", or "Record new take" buttons:
    python scripts/run_enrollment_panel.py

Or open a specific take/project directly:
    python scripts/run_enrollment_panel.py --project recordings/test_001.faceanim
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facepipeline.panel.enrollment_panel import main

if __name__ == "__main__":
    main()
