import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pace_ac.assets import ROOT, obtain, registry


def main():
    parser = argparse.ArgumentParser(
        description="Download and verify the frozen checkpoints."
    )
    group = parser.add_mutually_exclusive_group()
    for flag in ("inference-only", "evaluation", "all"):
        group.add_argument("--" + flag, action="store_true")
    parser.add_argument(
        "--verify-only", action="store_true", help="Verify all selected files offline."
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints")
    args = parser.parse_args()
    roles = (
        {"inference", "evaluation", "crossfit-evaluation"}
        if args.all
        else (
            {"evaluation", "crossfit-evaluation"} if args.evaluation else {"inference"}
        )
    )
    for record in registry():
        if record["group"] in ("checkpoint", "package") and record["role"] in roles:
            print(
                "Verified",
                obtain(record, args.output_dir, args.verify_only),
                flush=True,
            )


if __name__ == "__main__":
    main()
