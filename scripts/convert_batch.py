import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pace_ac.pipeline import batch

if __name__ == "__main__":
    batch()
