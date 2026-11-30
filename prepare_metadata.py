#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav_root", type=Path, required=True,
                    help="Root of the resampled L2-ARCTIC tree")
    ap.add_argument("--spk_table", type=Path, required=True,
                    help="Speaker metadata CSV")
    ap.add_argument("--out_csv", type=Path, required=True,
                    help="Output metadata CSV")
    args = ap.parse_args()

    wav_root = args.wav_root
    spk_df = pd.read_csv(args.spk_table)
    spk_df["speaker"] = spk_df["speaker"].astype(str)

    rows = []
    for wav in wav_root.rglob("*.wav"):

        rel = wav.relative_to(wav_root)
        parts = rel.parts
        speaker = parts[0]
        utt_stem = rel.stem

        rows.append({
            "path": str(rel).replace("\\", "/"),
            "speaker": speaker,
            "utt_id": f"{speaker}/{utt_stem}",
        })

    df_utt = pd.DataFrame(rows)
    if df_utt.empty:
        raise RuntimeError(f"No wav found under {wav_root}")

    df = df_utt.merge(spk_df, on="speaker", how="left")
    missing = df["gender"].isna().sum()
    if missing > 0:
        print(f"[WARN] {missing} rows missing speaker info in spk_table")

    cols = ["path", "speaker", "gender", "nationality", "accent", "region", "split", "utt_id"]
    df = df[cols]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"[OK] wrote {args.out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()
