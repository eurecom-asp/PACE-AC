#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute speaker preservation metrics for accent conversion outputs:
- SpkSim: cosine similarity between ECAPA embeddings of (src_wav, cv_wav)
- EER (sampled impostors): genuine = score(src_i, cv_i), impostor = score(src_i, cv_j) with spk(j)!=spk(i)

Supports two input formats:
(A) CSV has columns: src_wav, cv_wav              (best)
(B) CSV has columns: src_wav, tgt_acc (or tgt)    -> reconstruct cv_wav from outs_root + naming rule:
      cv = outs_root / f"to_{tgt}" / f"{SPK}_{UTT}__to_{tgt}.wav"

Outputs:
- <csv>.spk_raw.csv      row-level spksim + optional parsed tgt/spk
- <csv>.spk_summary.csv  overall + per-target summary (+ optional EER)

Deps:
  pip install speechbrain torchaudio pandas numpy
"""

import argparse
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torchaudio
try:
    from speechbrain.inference.speaker import SpeakerRecognition
except ImportError:
    from speechbrain.pretrained import SpeakerRecognition

# -------------------------
# utils
# -------------------------
def pick_device(s: str) -> torch.device:
    if s.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_audio_16k_mono(path: str, max_seconds: float = 0.0) -> torch.Tensor:
    """Return waveform as 1D float tensor (T,) at 16kHz mono."""
    wav, sr = torchaudio.load(path)  # (C,T)
    if wav.dim() == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    x = wav.squeeze(0).float()  # (T,)

    if max_seconds and max_seconds > 0:
        max_len = int(16000 * max_seconds)
        if x.numel() > max_len:
            x = x[:max_len]
    return x


@torch.inference_mode()
def embed_batch(verifier: SpeakerRecognition, waves_1d: List[torch.Tensor], device: torch.device) -> torch.Tensor:
    """waves_1d: list of (T,) -> returns (B, D) normalized embeddings."""
    batch = torch.nn.utils.rnn.pad_sequence(waves_1d, batch_first=True)  # (B,T)
    batch = batch.to(device)

    emb = verifier.encode_batch(batch)
    if emb.dim() == 3:
        emb = emb.squeeze(1)
    emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb


@torch.inference_mode()
def extract_embeddings_cached(
    verifier: SpeakerRecognition,
    paths: List[str],
    device: torch.device,
    batch_size: int,
    max_seconds: float,
    cache: Dict[str, Optional[torch.Tensor]],
) -> None:
    """Fill cache[path] = embedding (cpu) or None if failed."""
    todo = [p for p in paths if p not in cache]
    if not todo:
        return

    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        waves, ok_paths = [], []
        for p in chunk:
            try:
                waves.append(load_audio_16k_mono(p, max_seconds=max_seconds))
                ok_paths.append(p)
            except Exception as e:
                cache[p] = None
                print(f"[WARN] load failed: {p} ({e})")

        if not ok_paths:
            continue

        emb = embed_batch(verifier, waves, device=device).detach().cpu()
        for p, v in zip(ok_paths, emb):
            cache[p] = v


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sum(a * b).item())


def compute_eer(genuine: np.ndarray, impostor: np.ndarray) -> Tuple[float, float]:
    """Return (eer, thr). Higher score => more similar."""
    scores = np.concatenate([genuine, impostor])
    thr_list = np.unique(scores)
    best = (1.0, 0.0, 1e9)  # (eer, thr, |far-frr|)
    for thr in thr_list:
        far = np.mean(impostor >= thr)
        frr = np.mean(genuine < thr)
        d = abs(far - frr)
        eer = 0.5 * (far + frr)
        if d < best[2]:
            best = (float(eer), float(thr), float(d))
    return best[0], best[1]


def parse_spk_from_src(src_wav: str) -> str:
    """
    Robust speaker id parsing for L2-ARCTIC style:
      .../<SPK>/wav/<utt>.wav
    """
    p = Path(src_wav)
    parts = list(p.parts)
    # find ".../wav/<file>"
    for k in range(len(parts) - 1):
        if parts[k] == "wav" and k - 1 >= 0:
            return parts[k - 1]
    # fallback: try from filename prefix like "ABA_arctic_a0034__to_xxx.wav"
    name = p.name
    if "_" in name:
        return name.split("_", 1)[0]
    return ""


def parse_tgt_from_cv(cv_wav: str) -> str:
    """
    Infer tgt from directory name 'to_xxx' if present.
    """
    parts = list(Path(cv_wav).parts)
    for part in parts:
        if part.startswith("to_") and len(part) > 3:
            return part[3:]
    # fallback: from filename suffix '__to_xxx'
    name = Path(cv_wav).stem
    if "__to_" in name:
        return name.split("__to_")[-1]
    return ""


def reconstruct_cv_path(
    src_wav: str,
    tgt: str,
    outs_root: str,
    to_prefix: str = "to_",
    fname_template: str = "{spk}_{utt}__to_{tgt}.wav",
    glob_fallback: bool = True,
) -> str:
    """
    Build:
      outs_root / f"to_{tgt}" / f"{spk}_{utt}__to_{tgt}.wav"
    where spk is parsed from src path and utt is src stem.
    """
    spk = parse_spk_from_src(src_wav)
    utt = Path(src_wav).stem  # e.g., arctic_a0034
    tgt_norm = str(tgt).strip().lower()
    subdir = f"{to_prefix}{tgt_norm}"
    fname = fname_template.format(spk=spk, utt=utt, tgt=tgt_norm)
    cand = Path(outs_root) / subdir / fname
    if cand.exists():
        return str(cand)

    if glob_fallback:
        # fallback: search anywhere under to_{tgt} for matching pattern
        root = Path(outs_root) / subdir
        if root.exists():
            patt = f"{spk}_{utt}__to_{tgt_norm}.wav"
            hits = list(root.rglob(patt))
            if hits:
                return str(hits[0])
    return str(cand)  # may not exist; caller will mark missing


# -------------------------
# main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-csv", required=True, help="Input CSV (A: src_wav+cv_wav) or (B: src_wav+tgt_acc)")
    ap.add_argument("--outs-root", default="", help="Required for mode B: root containing to_{tgt}/ subfolders")
    ap.add_argument("--src-col", default="src_wav")
    ap.add_argument("--cv-col", default="cv_wav")
    ap.add_argument("--tgt-col", default="tgt_acc", help="Mode B: target accent column name (e.g., tgt_acc or tgt)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Crop audio to first N seconds (0=full)")
    ap.add_argument("--savedir", default="pretrained_models/spkrec-ecapa-voxceleb")

    # reconstruction options (mode B)
    ap.add_argument("--to-prefix", default="to_")
    ap.add_argument("--fname-template", default="{spk}_{utt}__to_{tgt}.wav")
    ap.add_argument("--no-glob-fallback", action="store_true")

    # EER options
    ap.add_argument("--impostor-per-row", type=int, default=20,
                    help="K impostor samples per row (0 disables EER). Use spk-mismatched rows only.")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.pairs_csv)
    if args.src_col not in df.columns:
        raise ValueError(f"missing src col: {args.src_col}")

    # decide mode
    has_cv = args.cv_col in df.columns and df[args.cv_col].notna().all()
    if not has_cv:
        if not args.outs_root:
            raise ValueError("cv_wav not found in CSV. Please provide --outs-root for reconstruction (mode B).")
        if args.tgt_col not in df.columns:
            raise ValueError(f"mode B needs target col --tgt-col (default {args.tgt_col}) in CSV.")
        # reconstruct cv_wav
        cv_list = []
        for r in df.itertuples(index=False):
            src = str(getattr(r, args.src_col))
            tgt = str(getattr(r, args.tgt_col))
            cv = reconstruct_cv_path(
                src_wav=src,
                tgt=tgt,
                outs_root=args.outs_root,
                to_prefix=args.to_prefix,
                fname_template=args.fname_template,
                glob_fallback=(not args.no_glob_fallback),
            )
            cv_list.append(cv)
        df[args.cv_col] = cv_list

    # parse spk/tgt for grouping and EER filtering
    src_paths = df[args.src_col].astype(str).tolist()
    cv_paths  = df[args.cv_col].astype(str).tolist()
    spk_ids = [parse_spk_from_src(p) for p in src_paths]
    tgt_ids = []
    if args.tgt_col in df.columns:
        tgt_ids = [str(x).strip().lower() for x in df[args.tgt_col].astype(str).tolist()]
    else:
        tgt_ids = [parse_tgt_from_cv(p).strip().lower() for p in cv_paths]

    # load ECAPA
    device = pick_device(args.device)
    verifier = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=args.savedir,
        run_opts={"device": str(device)},
    )

    # cache embeddings for unique paths
    cache: Dict[str, Optional[torch.Tensor]] = {}
    extract_embeddings_cached(verifier, list(set(src_paths + cv_paths)), device, args.batch_size, args.max_seconds, cache)

    # compute row-level spksim
    spksim = []
    missing = []
    for src, cv in zip(src_paths, cv_paths):
        e_src = cache.get(src, None)
        e_cv  = cache.get(cv, None)
        if e_src is None or e_cv is None:
            spksim.append(np.nan)
            missing.append(1)
        else:
            spksim.append(cosine(e_src, e_cv))
            missing.append(0)

    out = df.copy()
    out["spk_id"] = spk_ids
    out["tgt_acc_norm"] = tgt_ids
    out["spksim_cos"] = spksim
    out["missing_audio"] = missing

    raw_path = Path(args.pairs_csv + ".spk_raw.csv")
    out.to_csv(raw_path, index=False)
    print("[OK] wrote:", raw_path)

    # summary
    valid_mask = (out["missing_audio"] == 0) & out["spksim_cos"].notna()
    s = out.loc[valid_mask, "spksim_cos"]
    summary = {
        "n_rows": int(len(out)),
        "n_valid": int(valid_mask.sum()),
        "spksim_mean": float(s.mean()) if len(s) else np.nan,
        "spksim_std": float(s.std()) if len(s) else np.nan,
    }

    # per-target breakdown
    by_tgt = out.loc[valid_mask].groupby("tgt_acc_norm")["spksim_cos"].mean().to_dict()
    for k, v in by_tgt.items():
        summary[f"spksim_mean_tgt_{k}"] = float(v)

    # EER (sampled impostors)
    K = int(args.impostor_per_row)
    if K > 0:
        # use only valid rows
        idx = np.where(valid_mask.values)[0]
        if len(idx) >= 2:
            # genuine scores
            genuine = np.array([out.loc[i, "spksim_cos"] for i in idx], dtype=np.float32)

            # impostors: for each i, sample j with different speaker
            impostor_scores = []
            idx_list = idx.tolist()
            for i in idx_list:
                src_i = src_paths[i]
                spk_i = spk_ids[i]
                e_src_i = cache[src_i]
                # candidate impostors
                cand = [j for j in idx_list if spk_ids[j] != spk_i]
                if not cand:
                    continue
                for _ in range(K):
                    j = random.choice(cand)
                    e_cv_j = cache[cv_paths[j]]
                    impostor_scores.append(cosine(e_src_i, e_cv_j))

            if len(impostor_scores) > 0:
                impostor = np.array(impostor_scores, dtype=np.float32)
                eer, thr = compute_eer(genuine, impostor)
                summary["eer_sampled"] = float(eer)
                summary["eer_thr_sampled"] = float(thr)
                summary["eer_impostor_per_row"] = int(K)
            else:
                summary["eer_sampled"] = np.nan
                summary["eer_thr_sampled"] = np.nan
                summary["eer_impostor_per_row"] = int(K)

    sum_path = Path(args.pairs_csv + ".spk_summary.csv")
    pd.DataFrame([summary]).to_csv(sum_path, index=False)
    print("[OK] wrote:", sum_path)
    print(pd.DataFrame([summary]).T)


if __name__ == "__main__":
    main()
