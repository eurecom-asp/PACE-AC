import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pace_ac.assets import ROOT, digest, registry
import numpy as np


def main():
    p = argparse.ArgumentParser(
        description="Validate basis and six banks, including rebuilt assets."
    )
    p.add_argument("--asset-dir", type=Path, default=ROOT / "assets")
    p.add_argument(
        "--historical", action="store_true", help="Require exact audited bytes."
    )
    args = p.parse_args()
    for row in registry():
        if row["group"] != "asset" or row["role"] != "inference":
            continue
        path = args.asset_dir / row["path"]
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        basis = path.name == "U_nat.npy"
        if (
            arr.ndim != 2
            or (
                arr.shape != (1024, 4)
                if basis
                else arr.shape[1] != 1024 or len(arr) < 4
            )
            or not np.issubdtype(arr.dtype, np.floating)
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"Invalid matrix {path}: {arr.shape}")
        match = digest(path) == row["sha256"]
        if args.historical and not match:
            raise ValueError(f"Checksum mismatch: {path}")
        print(path, arr.shape, arr.dtype, "historical" if match else "rebuilt")


if __name__ == "__main__":
    main()
