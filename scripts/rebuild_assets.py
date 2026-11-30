"""Rebuild six reference banks and the rank-four basis using the RC2 algorithms."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pace_ac.assets import ROOT, digest
from pace_ac.pipeline import checkpoints, model_env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--asset-dir", type=Path, default=ROOT / "assets")
    p.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--work-dir", type=Path, default=Path("data/rebuild"))
    p.add_argument(
        "--metadata",
        type=Path,
        help="Existing metadata with relative audio paths and train split.",
    )
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if any((a.asset_dir / sub).exists() for sub in ("banks", "subspaces")):
        raise FileExistsError("Choose a fresh asset directory.")
    a.work_dir.mkdir(exist_ok=True, parents=True)
    a.asset_dir.mkdir(exist_ok=True, parents=True)
    env = model_env(checkpoints(a.checkpoint_dir))

    def run(script, *args):
        subprocess.run(
            [sys.executable, str(ROOT / script), *map(str, args)], env=env, check=True
        )

    meta = a.metadata or a.work_dir / "metadata.csv"
    if a.metadata is None:
        run("scripts/prepare_l2arctic.py", "--data-root", a.data_root, "--output", meta)
    with meta.open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    if {r["accent"] for r in rows} != {
        "arabic",
        "chinese",
        "hindi",
        "korean",
        "spanish",
        "vietnamese",
    } or len({r["gender"] for r in rows}) != 2:
        raise ValueError("Training requires six accents and two gender labels.")
    for row in rows:
        if not (a.data_root / row["path"]).is_file():
            raise FileNotFoundError(row["path"])
    from pace_ac.pipeline import save_csv

    training = a.work_dir / "training_only.csv"
    save_csv(training, rows, rows[0].keys())
    emb = a.work_dir / "embeddings"
    if emb.exists():
        raise FileExistsError(
            f"Use a fresh work directory to avoid mixing embedding versions: {emb}"
        )
    run(
        "scripts/extract_embeddings.py",
        "--metadata",
        training,
        "--wav_root",
        a.data_root,
        "--out_dir",
        emb,
        "--layer",
        6,
        "--frame-level",
        "--device",
        a.device,
    )
    for row in rows:
        if not (emb / "train" / (row["utt_id"] + ".npy")).is_file():
            raise RuntimeError(f"Missing embeddings for {row['utt_id']}")
    run(
        "scripts/learn_subspaces.py",
        "--metadata",
        training,
        "--emb_dir",
        emb,
        "--out_dir",
        a.asset_dir / "subspaces",
        "--r_nat",
        4,
    )
    run(
        "scripts/build_banks.py",
        "--strict",
        "--metadata",
        training,
        "--wav_root",
        a.data_root,
        "--out_dir",
        a.asset_dir / "banks",
        "--device",
        a.device,
    )
    run("scripts/check_assets.py", "--asset-dir", a.asset_dir)
    info = {
        "metadata_sha256": digest(training),
        "input_count": len(rows),
        "source_root": str(a.data_root.resolve()),
        "seed": 1234,
        "layer": 6,
        "assets": {
            str(x.relative_to(a.asset_dir)): digest(x)
            for x in sorted(a.asset_dir.rglob("*.npy"))
        },
    }
    (a.asset_dir / "rebuilt_provenance.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
