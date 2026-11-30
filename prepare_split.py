#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Prepare a speaker-stratified split and enumerate cross-accent test pairs."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

ACCENT_LIST = ["Arabic", "Chinese", "Hindi", "Korean", "Spanish", "Vietnamese"]


def normalize_accent(a: str) -> str:
    """Normalize casing of accent labels."""
    if pd.isna(a):
        return a
    a = str(a).strip()
    a_norm = a.capitalize()
    mapping = {
        "Arabic": "Arabic",
        "Chinese": "Chinese",
        "Hindi": "Hindi",
        "Korean": "Korean",
        "Spanish": "Spanish",
        "Vietnamese": "Vietnamese",
    }
    return mapping.get(a_norm, a)


def train_test_split_per_speaker_fixed(df, col_spk, test_per_spk=50, seed=1234):
    """Sample a fixed test count per speaker, capped by available utterances."""
    rng = np.random.RandomState(seed)
    splits = []

    for spk, df_spk in df.groupby(col_spk):
        idx = np.arange(len(df_spk))
        rng.shuffle(idx)

        n_total = len(idx)
        n_test = min(test_per_spk, n_total)
        test_idx = idx[:n_test]

        split_col = pd.Series(["train"] * n_total, index=df_spk.index)
        split_col.iloc[test_idx] = "test"

        tmp = df_spk.copy()
        tmp["split"] = split_col
        splits.append(tmp)

        print(f"[INFO] speaker {spk}: total={n_total}, test={n_test}, train={n_total - n_test}")

    df_out = pd.concat(splits, axis=0).reset_index(drop=True)
    return df_out


def get_target_accents_for_test_sample(src_acc: str):
    """Enumerate target accents for one source using the historical mapping."""
    src_acc_norm = normalize_accent(src_acc)

    targets = []
    for cand in ACCENT_LIST:
        cand_norm = normalize_accent(cand)

        if cand_norm == src_acc_norm:
            if src_acc_norm == "Chinese":
                tgt = "Spanish"
            else:
                tgt = "Chinese"
        else:
            tgt = cand_norm

        if tgt == src_acc_norm:
            continue
        if tgt not in targets:
            targets.append(tgt)

    if len(targets) < 5:
        print(f"[WARN] src_acc={src_acc_norm} has fewer than five targets: {targets}")
    return targets[:5]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=str, required=True,
                        help="Input metadata CSV")
    parser.add_argument("--out-dir", type=str, required=True,
                        help="Directory for split metadata and test pairs")
    parser.add_argument("--test_per_spk", type=int, default=50,
                        help="Test utterances per speaker (default 50)")
    parser.add_argument("--seed", type=int, default=1234,
                        help="Random seed")


    parser.add_argument("--col-spk", type=str, default="spk",
                        help="Speaker column (default spk)")
    parser.add_argument("--col-accent", type=str, default="accent",
                        help="Accent column (default accent)")
    parser.add_argument("--col-utt", type=str, default="utt_id",
                        help="Utterance ID column")
    parser.add_argument("--col-wav", type=str, default="wav_path",
                        help="Audio path column")
    parser.add_argument("--col-text", type=str, default="",
                        help="Optional transcript column")

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading metadata: {args.metadata}")
    df = pd.read_csv(args.metadata)
    print(f"[INFO] Columns: {list(df.columns)}")


    required = {
        "spk": args.col_spk,
        "accent": args.col_accent,
        "utt_id": args.col_utt,
        "wav_path": args.col_wav,
    }
    for logical_name, col in required.items():
        if col not in df.columns:
            raise ValueError(f"Metadata lacks column {logical_name} (expected: {col})")

    col_spk = args.col_spk
    col_accent = args.col_accent
    col_utt = args.col_utt
    col_wav = args.col_wav


    col_text = args.col_text
    if col_text and (col_text not in df.columns):
        print(f"[WARN] Transcript column {col_text} is missing; continuing without transcripts.")
        col_text = ""


    df[col_accent] = df[col_accent].apply(normalize_accent)


    print(f"[INFO] Sampling {args.test_per_spk} test items per speaker (seed={args.seed})")
    df_split = train_test_split_per_speaker_fixed(
        df, col_spk=col_spk, test_per_spk=args.test_per_spk, seed=args.seed
    )

    split_path = out_dir / "metadata_split_l2arctic.csv"
    df_split.to_csv(split_path, index=False)
    print(f"[INFO] Wrote split metadata: {split_path}")


    print("[INFO] Building five target pairs per test utterance")
    df_test = df_split[df_split["split"] == "test"].copy()

    ac_rows = []
    for _, row in df_test.iterrows():
        src_spk = row[col_spk]
        src_acc = row[col_accent]
        utt_id = row[col_utt]
        wav_path = row[col_wav]

        if col_text:
            text = row[col_text]
        else:
            text = ""

        target_accents = get_target_accents_for_test_sample(src_acc)

        for tgt_acc in target_accents:
            ac_rows.append({
                "src_spk": src_spk,
                "src_acc": src_acc,
                "tgt_acc": tgt_acc,
                "utt_id": utt_id,
                "wav_path": wav_path,
                "text": text,
            })

    df_ac = pd.DataFrame(ac_rows)
    ac_path = out_dir / "ac_pairs_test.csv"
    df_ac.to_csv(ac_path, index=False)

    print(f"[INFO] Wrote test pairs: {ac_path}")
    print(f"[INFO] Test utterances: {len(df_test)}, conversion pairs: {len(df_ac)}")
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
