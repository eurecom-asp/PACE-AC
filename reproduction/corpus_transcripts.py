"""Build the transcript index for the archived crossfit scorer."""

import argparse, csv, json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    protocol = Path(__file__).resolve().parents[1] / "protocols/crossfit"
    foldmap = {}
    for fold in range(4):
        with (protocol / f"fold{fold}.csv").open() as f:
            foldmap.update({r["src_spk"]: fold for r in csv.DictReader(f)})
    a.output_dir.mkdir(parents=True, exist_ok=False)
    from contextlib import ExitStack

    with ExitStack() as stack, a.metadata.open() as f:
        handles = {}
        for fold in range(4):
            path = a.output_dir / f"fold{fold}"
            path.mkdir()
            handles[fold] = stack.enter_context((path / "test.jsonl").open("w"))
        for r in csv.DictReader(f):
            stem = Path(r["path"]).stem
            name = Path(r["speaker"]) / "transcript" / (stem + ".txt")
            path = a.data_root / name
            if not path.exists() and a.data_root.name == "wav16":
                path = a.data_root.parent / name
            text = path.read_text().strip()
            if not text:
                raise ValueError(f"Empty transcript: {path}")
            print(
                json.dumps(
                    {
                        "speaker": r["speaker"],
                        "utt_id": r["utt_id"],
                        "wav_path": r["path"],
                        "text": text,
                    }
                ),
                file=handles[foldmap[r["speaker"]]],
            )


if __name__ == "__main__":
    main()
