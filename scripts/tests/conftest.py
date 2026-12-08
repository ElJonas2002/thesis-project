import sys
from pathlib import Path

# The benchmark is a script, not a package: make it and `retired_frontends` importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
