"""Import an authorized local archive or check a locally rebuilt asset set."""

import argparse
import json
import subprocess
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pace_ac.assets import ROOT, valid, registry, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--rebuild-from",
        type=Path,
        help="Rebuild locally from an authorized unpacked L2-ARCTIC corpus.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--work-dir", type=Path, default=Path("data/rebuild"))
    source.add_argument("--archive", type=Path, help="Authorized private asset archive")
    parser.add_argument(
        "--asset-dir", "--output-dir", type=Path, default=ROOT / "assets"
    )
    args = parser.parse_args()
    if args.rebuild_from:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/rebuild_assets.py"),
                "--data-root",
                str(args.rebuild_from),
                "--asset-dir",
                str(args.asset_dir),
                "--device",
                args.device,
                "--checkpoint-dir",
                str(args.checkpoint_dir),
                "--work-dir",
                str(args.work_dir),
            ],
            check=True,
        )
        return
    records = [r for r in registry() if r["group"] in ("asset", "metadata")]
    if args.archive:
        args.asset_dir.mkdir(parents=True, exist_ok=True)
        with (
            tarfile.open(args.archive) as source,
            tempfile.TemporaryDirectory(dir=args.asset_dir) as td,
        ):
            for r in records:
                member = source.getmember(r["path"])
                if not member.isfile() or member.size != r["size"]:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                path = Path(td) / r["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as inp, path.open("wb") as out:
                    shutil.copyfileobj(inp, out)
                if not valid(path, r):
                    raise ValueError(f"Invalid asset checksum: {member.name}")
            for r in records:
                dest = args.asset_dir / r["path"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                (Path(td) / r["path"]).replace(dest)
    bad = [r["path"] for r in records if not valid(args.asset_dir / r["path"], r)]
    if (
        bad
        and not args.archive
        and (args.asset_dir / "rebuilt_provenance.json").is_file()
    ):
        provenance = json.loads(
            (args.asset_dir / "rebuilt_provenance.json").read_text()
        )
        for r in records:
            if r["group"] == "asset" and digest(
                args.asset_dir / r["path"]
            ) != provenance["assets"].get(r["path"]):
                raise ValueError(f"Local rebuild checksum mismatch: {r['path']}")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/check_assets.py"),
                "--asset-dir",
                str(args.asset_dir),
            ],
            check=True,
        )
        print("Verified against local rebuild receipt.")
        return
    if bad:
        raise SystemExit(
            "Missing or different historical assets: "
            + ", ".join(bad)
            + ". No public archive is available. Follow docs/DATA_PREPARATION.md to rebuild, or import with --archive."
        )
    print("All historical asset checksums match.")


if __name__ == "__main__":
    main()
