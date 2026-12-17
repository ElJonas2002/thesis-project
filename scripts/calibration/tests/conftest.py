import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# These tests need OpenCV's hand-eye solvers, which the project .venv (OpenCV 5.0) lacks.
# Run them with scripts/calibration/.venv (see README.md).
if not hasattr(cv2, 'calibrateHandEye'):
    collect_ignore_glob = ['test_*.py']
    print(f'scripts/calibration/tests skipped: OpenCV {cv2.__version__} has no calibrateHandEye; '
          'use scripts/calibration/.venv', file=sys.stderr)
