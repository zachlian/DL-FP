"""Project paths. Datasets and weights live outside git (see .gitignore)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights"
OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "results"
