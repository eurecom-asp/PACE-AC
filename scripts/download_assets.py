"""Import an authorized local archive or check a locally rebuilt asset set."""
import argparse
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pace_ac.assets import ROOT, valid, registry

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Authorized private asset archive")
    parser.add_argument("--asset-dir","--output-dir",type=Path,default=ROOT/"assets")
    args=parser.parse_args()
    records=[r for r in registry() if r["group"] in ("asset","metadata")]
    if args.archive:
        args.asset_dir.mkdir(parents=True,exist_ok=True)
        with tarfile.open(args.archive) as source, tempfile.TemporaryDirectory(dir=args.asset_dir) as td:
            for r in records:
                member=source.getmember(r["path"])
                if not member.isfile() or member.size != r["size"]:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                path=Path(td)/r["path"]
                path.parent.mkdir(parents=True,exist_ok=True)
                with source.extractfile(member) as inp, path.open("wb") as out:
                    shutil.copyfileobj(inp,out)
                if not valid(path,r):
                    raise ValueError(f"Invalid asset checksum: {member.name}")
            for r in records:
                dest=args.asset_dir/r["path"]
                dest.parent.mkdir(parents=True,exist_ok=True)
                (Path(td)/r["path"]).replace(dest)
    bad=[r["path"] for r in records if not valid(args.asset_dir/r["path"],r)]
    if bad:
        raise SystemExit("Missing or different historical assets: "+", ".join(bad)+". No public archive is available. Follow docs/DATA_PREPARATION.md to rebuild, or import with --archive.")
    print("All historical asset checksums match.")

if __name__ == "__main__":
    main()
