#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torchaudio
from tqdm import tqdm
from transformers import AutoConfig, pipeline


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def canonicalize_accent_label(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    s = str(text).strip().lower()
    s = re.sub(r"[^a-z]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    alias_groups = {
        "arabic": ["arabic", "arab"],
        "chinese": ["chinese", "mandarin", "zh", "cn"],
        "hindi": ["hindi", "indian"],
        "korean": ["korean", "korea"],
        "spanish": ["spanish", "espanol", "spain"],
        "vietnamese": ["vietnamese", "vietnam", "viet"],
    }

    for canon, aliases in alias_groups.items():
        for a in aliases:
            if a in s:
                return canon
    return None


def parse_device_for_pipeline(device_str: str) -> int:
    ds = str(device_str).strip().lower()
    if ds == "cpu":
        return -1
    if ds == "cuda":
        return 0
    if ds.startswith("cuda:"):
        try:
            return int(ds.split(":")[1])
        except Exception:
            return 0
    return -1


def load_audio_for_hf(path: str, max_seconds: float) -> Dict[str, np.ndarray]:
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0, keepdim=False)

    if max_seconds > 0:
        max_len = int(sr * max_seconds)
        wav = wav[:max_len]

    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
        sr = 16000

    return {
        "array": wav.cpu().numpy().astype(np.float32),
        "sampling_rate": sr,
    }


def infer_one(
    clf,
    num_labels: int,
    wav_path: str,
    target_acc: str,
    max_seconds: float,
) -> Tuple[Optional[str], float, List[Dict[str, float]]]:
    audio = load_audio_for_hf(wav_path, max_seconds=max_seconds)
    outputs = clf(audio, top_k=num_labels)

    if not isinstance(outputs, list):
        outputs = [outputs]

    scored: List[Dict[str, float]] = []
    for item in outputs:
        label = str(item.get("label", ""))
        score = float(item.get("score", 0.0))
        scored.append(
            {
                "label": label,
                "score": score,
                "canon": canonicalize_accent_label(label),
            }
        )

    scored = sorted(scored, key=lambda x: x["score"], reverse=True)

    pred_canon = None
    if len(scored) > 0:
        pred_canon = scored[0]["canon"]

    tgt_canon = canonicalize_accent_label(target_acc)
    target_prob = 0.0
    if tgt_canon is not None:
        for item in scored:
            if item["canon"] == tgt_canon:
                target_prob += item["score"]

    return pred_canon, target_prob, scored


def eval_one_pairs_csv(
    pairs_csv: Path,
    clf,
    num_labels: int,
    max_seconds: float,
    also_src: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(pairs_csv)
    if "cv_wav" not in df.columns:
        raise ValueError(f"{pairs_csv} missing required column: cv_wav")
    if "tgt_acc" not in df.columns:
        raise ValueError(f"{pairs_csv} missing required column: tgt_acc")

    raw_rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"ACC {pairs_csv.name}"):
        cv_wav = str(row["cv_wav"])
        tgt_acc = str(row["tgt_acc"])
        src_wav = str(row["src_wav"]) if "src_wav" in row and pd.notna(row["src_wav"]) else None
        src_acc = str(row["src_acc"]) if "src_acc" in row and pd.notna(row["src_acc"]) else None

        pred_acc_cv, target_prob_cv, scored_cv = infer_one(
            clf=clf,
            num_labels=num_labels,
            wav_path=cv_wav,
            target_acc=tgt_acc,
            max_seconds=max_seconds,
        )

        raw = {
            "src_wav": src_wav,
            "cv_wav": cv_wav,
            "src_acc": src_acc,
            "tgt_acc": tgt_acc,
            "pred_acc_cv": pred_acc_cv,
            "target_prob_cv": target_prob_cv,
            "is_target_cv": float(
                pred_acc_cv == canonicalize_accent_label(tgt_acc)
            ) if pred_acc_cv is not None else np.nan,
            "top1_label_cv": scored_cv[0]["label"] if len(scored_cv) else None,
            "top1_score_cv": scored_cv[0]["score"] if len(scored_cv) else np.nan,
        }

        if also_src and src_wav is not None and src_acc is not None:
            pred_acc_src, source_prob_src, scored_src = infer_one(
                clf=clf,
                num_labels=num_labels,
                wav_path=src_wav,
                target_acc=src_acc,
                max_seconds=max_seconds,
            )
            raw.update(
                {
                    "pred_acc_src": pred_acc_src,
                    "source_prob_src": source_prob_src,
                    "is_source_src": float(
                        pred_acc_src == canonicalize_accent_label(src_acc)
                    ) if pred_acc_src is not None else np.nan,
                    "top1_label_src": scored_src[0]["label"] if len(scored_src) else None,
                    "top1_score_src": scored_src[0]["score"] if len(scored_src) else np.nan,
                }
            )

        raw_rows.append(raw)

    raw_df = pd.DataFrame(raw_rows)

    summary = {
        "n_rows": int(len(raw_df)),
        "target_acc_cv": float(raw_df["is_target_cv"].dropna().mean()) if raw_df["is_target_cv"].notna().any() else np.nan,
        "target_prob_cv": float(raw_df["target_prob_cv"].mean()) if len(raw_df) > 0 else np.nan,
        "n_target_valid": int(raw_df["is_target_cv"].notna().sum()),
    }

    if also_src and "is_source_src" in raw_df.columns:
        summary["source_acc_src"] = float(raw_df["is_source_src"].dropna().mean()) if raw_df["is_source_src"].notna().any() else np.nan
        summary["source_prob_src"] = float(raw_df["source_prob_src"].mean()) if raw_df["source_prob_src"].notna().any() else np.nan

    summary_df = pd.DataFrame([summary])
    return raw_df, summary_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-csv", type=str, nargs="+", required=True, help="One or more pairs CSV files")
    parser.add_argument("--model-id", type=str, required=True, help="HF model id or local model path")
    parser.add_argument("--revision", default="0f2278352fca960771fd476bec4a6e61a28cda3c", help="Pinned classifier revision; ignored for local model directory")
    parser.add_argument("--device", type=str, default="cuda", help="cpu / cuda / cuda:0")
    parser.add_argument("--batch-size", type=int, default=8, help="Kept for interface compatibility")
    parser.add_argument("--max-seconds", type=float, default=12.0, help="Crop each audio to first N seconds")
    parser.add_argument("--also-src", action="store_true", help="Also run classifier on src_wav")
    args = parser.parse_args()

    pipe_device = parse_device_for_pipeline(args.device)
    config = AutoConfig.from_pretrained(args.model_id, revision=args.revision)
    id2label = getattr(config, "id2label", None)
    num_labels = len(id2label) if isinstance(id2label, dict) and len(id2label) > 0 else 6

    clf = pipeline(
        task="audio-classification",
        model=args.model_id,
        device=pipe_device,
        revision=args.revision,
    )

    for csv_path in args.pairs_csv:
        pairs_csv = Path(csv_path)
        raw_df, summary_df = eval_one_pairs_csv(
            pairs_csv=pairs_csv,
            clf=clf,
            num_labels=num_labels,
            max_seconds=float(args.max_seconds),
            also_src=bool(args.also_src),
        )

        raw_out = Path(str(pairs_csv) + ".accent_raw.csv")
        summary_out = Path(str(pairs_csv) + ".accent_summary.csv")

        raw_df.to_csv(raw_out, index=False)
        summary_df.to_csv(summary_out, index=False)

        print(f"[OK] wrote: {raw_out}")
        print(f"[OK] wrote: {summary_out}")
        print(summary_df.T)


if __name__ == "__main__":
    main()
