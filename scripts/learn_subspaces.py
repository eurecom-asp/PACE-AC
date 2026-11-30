"""Run the original learn subspaces stage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learn_subspaces import main

if __name__ == "__main__":
    main()
