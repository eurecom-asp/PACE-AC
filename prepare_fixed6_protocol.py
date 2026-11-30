#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ACCENTS_DEFAULT = ["arabic", "chinese", "hindi", "korean", "spanish", "vietnamese"]


def norm_acc(x: str) -> str:
    return str(x).strip().lower()


def norm_utt_id(x: str) -> str:
    x = str(x).strip().replace("\\", "/")
    parts = [p for p in x.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[-2]}_{parts[-1]}"
    return parts[-1]


def pick_col(df: pd.DataFrame, candidates: List[str], required: bool = True) -> str | None:
    c = next((c for c in candidates if c in df.columns), None)
    if c is None and required:
        raise ValueError(f"Need one of columns: {candidates}")
    return c


def balanced_counts(total: int, groups: List[str]) -> dict:
    base = total // len(groups)
    rem = total % len(groups)
    return {g: base + (1 if i < rem else 0) for i, g in enumerate(groups)}


def sample_keys_balanced(df_keys: pd.DataFrame, accents: List[str], total_keys: int, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    counts = balanced_counts(total_keys, accents)
    chunks = []
    for acc in accents:
        g = df_keys[df_keys["src_acc_norm"] == acc].reset_index(drop=True)
        need = counts[acc]
        if len(g) < need:
            raise RuntimeError(f"accent={acc} only has {len(g)} unique keys < requested {need}")
        idx = rng.choice(len(g), size=need, replace=False)
        chunks.append(g.iloc[idx].copy())
    out = pd.concat(chunks, ignore_index=True)
    return out.sort_values(["src_acc_norm", "src_spk", "utt_id"]).reset_index(drop=True)


def build_jobs(selected: pd.DataFrame, accents: List[str], wav_root: Path) -> pd.DataFrame:
    rows = []
    for _, r in selected.iterrows():
        src_acc = r["src_acc_norm"]
        for tgt_acc in accents:
            if tgt_acc == src_acc:
                continue
            wav_rel = str(r["wav_rel"])
            p = Path(wav_rel)
            src_wav = p if p.is_absolute() else (wav_root / p)
            rows.append(
                {
                    "src_wav": str(src_wav.resolve()),
                    "tgt_acc": tgt_acc,
                    "src_acc": src_acc,
                    "utt_id": norm_utt_id(r["utt_id"]),
                    "src_spk": r["src_spk"],
                    "wav_rel": wav_rel,
                }
            )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--wav_root", type=Path, required=True)
    ap.add_argument("--accents", nargs="*", default=ACCENTS_DEFAULT)
    ap.add_argument("--total_keys_full", type=int, default=1000,
                    help="Total number of unique source keys in the full set. 1000 -> 5000 pairs under 6 accents.")
    ap.add_argument("--total_keys_sweep", type=int, default=300,
                    help="Total number of unique source keys in the sweep/dev set. 300 -> 1500 pairs under 6 accents.")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--filter_split", type=str, default="")
    ap.add_argument("--col_src_spk", type=str, default="src_spk")
    ap.add_argument("--col_utt", type=str, default="utt_id")
    ap.add_argument("--col_src_acc", type=str, default="src_acc")
    ap.add_argument("--col_wav_rel", type=str, default="")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.in_csv)
    if args.filter_split:
        if "split" not in df.columns:
            raise ValueError("--filter_split was set but input csv has no 'split' column")
        df = df[df["split"].astype(str).str.lower() == args.filter_split.lower()].copy()

    col_spk = args.col_src_spk if args.col_src_spk in df.columns else pick_col(df, ["src_spk", "speaker", "spk"])
    col_utt = args.col_utt if args.col_utt in df.columns else pick_col(df, ["utt_id", "src_utt", "sentence_id", "wav_rel"])
    col_acc = args.col_src_acc if args.col_src_acc in df.columns else pick_col(df, ["src_acc", "accent", "l1"])
    if args.col_wav_rel and args.col_wav_rel in df.columns:
        col_wav = args.col_wav_rel
    else:
        col_wav = pick_col(df, ["wav_rel", "src_wav", "wav_path", "path"])

    work = pd.DataFrame(
        {
            "src_spk": df[col_spk].astype(str),
            "utt_id": df[col_utt].astype(str),
            "src_acc_norm": df[col_acc].map(norm_acc),
            "wav_rel": df[col_wav].astype(str),
        }
    )
    accents = [norm_acc(a) for a in args.accents]
    work = work[work["src_acc_norm"].isin(accents)].copy()
    if len(work) == 0:
        raise RuntimeError("No rows left after accent filtering.")

    # one unique source key = one unique utterance from one speaker
    df_keys = work.drop_duplicates(subset=["src_spk", "utt_id"]).reset_index(drop=True)

    selected_full = sample_keys_balanced(df_keys, accents, args.total_keys_full, args.seed)
    selected_sweep = sample_keys_balanced(df_keys, accents, args.total_keys_sweep, args.seed + 1)

    pairs_full = build_jobs(selected_full, accents, args.wav_root)
    pairs_sweep = build_jobs(selected_sweep, accents, args.wav_root)

    selected_full.to_csv(out_dir / "selected_source_keys_full.csv", index=False)
    selected_sweep.to_csv(out_dir / "selected_source_keys_sweep.csv", index=False)
    pairs_full.to_csv(out_dir / "pairs_full.csv", index=False)
    pairs_sweep.to_csv(out_dir / "pairs_sweep.csv", index=False)
    pairs_full.to_csv(out_dir / "jobs_full.csv", index=False)
    pairs_sweep.to_csv(out_dir / "jobs_sweep.csv", index=False)

    meta = {
        "accents": accents,
        "total_keys_full": int(args.total_keys_full),
        "total_keys_sweep": int(args.total_keys_sweep),
        "pairs_full": int(len(pairs_full)),
        "pairs_sweep": int(len(pairs_sweep)),
        "full_counts_by_src_acc": selected_full["src_acc_norm"].value_counts().sort_index().to_dict(),
        "sweep_counts_by_src_acc": selected_sweep["src_acc_norm"].value_counts().sort_index().to_dict(),
        "note": "Under 6 accents, total_pairs = total_source_keys * 5 because each source is converted to the other five accents.",
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[OK] wrote:", out_dir)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
