"""Build portable metadata from an authorized unpacked L2-ARCTIC corpus."""

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pace_ac.assets import ROOT
from pace_ac.pipeline import save_csv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory containing SPEAKER/wav/*.wav",
    )
    p.add_argument("--output", "--metadata", type=Path, default=Path("data/train.csv"))
    a = p.parse_args()
    with (ROOT / "protocols/speakers.csv").open() as f:
        speakers = list(csv.DictReader(f))
    with (ROOT / "protocols/jobs_full.csv").open() as f:
        held = {r["wav_rel"] for r in csv.DictReader(f)}
    rows = []
    for speaker in speakers:
        folder = a.data_root / speaker["speaker"] / "wav"
        for wav in sorted(folder.glob("*.wav")):
            key = speaker["speaker"] + "/" + wav.stem
            rows.append(
                dict(
                    **speaker,
                    utt_id=key,
                    path=wav.relative_to(a.data_root).as_posix(),
                    split="test" if wav.relative_to(a.data_root).as_posix() in held else "train",
                )
            )
    if not rows:
        raise ValueError(f"No SPEAKER/wav/*.wav under {a.data_root}")
    a.output.parent.mkdir(exist_ok=True, parents=True)
    save_csv(a.output, rows, ["speaker", "gender", "accent", "utt_id", "path", "split"])
    print(
        f"{len(rows)} utterances, {sum(r['split']=='train' for r in rows)} training; wrote {a.output}"
    )


if __name__ == "__main__":
    main()
