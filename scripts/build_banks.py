"""Run the original build banks stage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_banks import main

if __name__ == "__main__":
    main()
