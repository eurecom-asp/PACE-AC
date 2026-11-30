#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract frozen WavLM features or block means using portable corpus metadata."""

import argparse, re, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent  # project root (e.g., .../mkl-vc)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# -------------------------
# Backends: loader helpers
# -------------------------
def get_backend(device: str):
    from convert_with_vocoder import build_wavlm
    return "wavlm_local", build_wavlm(torch.device(device)), 1024


# -------------------------
# Audio / feature utils
# -------------------------
def resolve_path(p: str | Path, wav_root: str | None) -> str:
    p = Path(p)
    if p.is_absolute():
        return str(p)
    if wav_root:
        cand = Path(wav_root) / p
        if cand.exists():
            return str(cand)
        cand2 = Path(wav_root) / "wav" / p
        if cand2.exists():
            return str(cand2)
    return str(p)  # fallback: as-is


def load_wav_any(path: str | Path, target_sr: int):
    wav, sr = torchaudio.load(path)  # (C, T)
    if wav.size(0) > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    return wav, sr  # (1, T), sr


@torch.inference_mode()
def frame_embeddings(backend_name: str, model: torch.nn.Module, wav: torch.Tensor, device: str, layer=None):
    """
    Returns (T, D) float32
    """
    x = wav.to(device)  # (1, T)
    if backend_name == "wavlm_local":
        # local WavLM expects extract_features; returns tuple(list_of_layers, ...)
        feats = model.extract_features(x, output_layer=layer)[0]  # (1, T, 1024)
        H = feats
    elif backend_name == "wavlm_hf":
        out = model(x, output_hidden_states=True)
        H = out.last_hidden_state  # (1, T, hidden)
    else:  # hubert_torchaudio
        H, _ = model(x)  # (1, T, 768)

    H = H.squeeze(0).contiguous().float().cpu()  # (T, D)
    return H


def blocks_mean(feats: torch.Tensor, num_samples: int, sr: int = 16000,
                block_sec: float = 1.0, block_hop: float = 1.0):
    """
    Convert frame-level (T,D) to block-level mean (N,D).
    fps is estimated from T / duration to adapt to different backends (~50Hz).
    Default hop=1.0 (non-overlap).
    """
    T, D = feats.shape
    secs = max(1e-6, num_samples / float(sr))
    fps = max(1, int(round(T / secs)))
    win = max(1, int(block_sec * fps))
    step = max(1, int(block_hop * fps))
    outs = []
    for s in range(0, max(1, T - win + 1), step):
        e = min(T, s + win)
        outs.append(feats[s:e].mean(dim=0, keepdim=True))
    return torch.cat(outs, dim=0) if outs else feats.mean(dim=0, keepdim=True)


# -------------------------
# Main
# -------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--out_dir", "--output-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--wav_root", "--data-root", type=str, default=None)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--layer", type=int, default=None, help="Use 6 for paper frame features; omitted reproduces older extractor last-layer behavior")
    ap.add_argument("--frame-level", action="store_true", help="Save all frames instead of temporal block means")
    ap.add_argument("--block_sec", type=float, default=1.0)
    ap.add_argument("--block_hop", type=float, default=1.0)
    ap.add_argument("--path_col", type=str, default="path")
    ap.add_argument("--uttid_col", type=str, default="utt_id")
    ap.add_argument("--split_col", type=str, default="split")
    return ap.parse_args()


def main():
    args = parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    # load metadata
    df = pd.read_csv(args.metadata)
    df.columns = [c.strip().lower() for c in df.columns]

    # ensure required cols (auto-create if missing)
    if args.path_col not in df.columns:
        raise ValueError(f"metadata must contain '{args.path_col}', got: {df.columns.tolist()}")
    if args.split_col not in df.columns:
        df[args.split_col] = "train"
    if args.uttid_col not in df.columns:
        def make_utt_id(p):
            p = Path(p)
            spk = p.parent.name if p.parent.name != "wav" else p.parent.parent.name
            return f"{spk}/{p.stem}"
        df[args.uttid_col] = df[args.path_col].map(make_utt_id)

    # backend
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        args.device = "cpu"
    backend_name, model, out_dim = get_backend(args.device)

    # iterate
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, dfg in df.groupby(df[args.split_col].astype(str)):
        out_split = args.out_dir / split
        out_split.mkdir(parents=True, exist_ok=True)

        pbar = tqdm(dfg.itertuples(index=False), total=len(dfg), desc=f"Split {split}")
        for row in pbar:
            row = row._asdict() if hasattr(row, "_asdict") else dict(row._mapping)
            # resolve path
            p = resolve_path(row[args.path_col], args.wav_root)
            # build dst
            rel = row[args.uttid_col]  # e.g., p225/p225_001
            dst = out_split / f"{rel}.npy"
            dst.parent.mkdir(parents=True, exist_ok=True)

            # load wav
            try:
                wav, sr = load_wav_any(p, args.sr)  # (1,T), sr
                if wav.numel() < args.sr * 0.1:
                    print(f"[WARN] very short, skip: {p}")
                    continue
            except Exception as e:
                print(f"[WARN] load fail: {p} | {e}")
                continue

            # embed
            try:
                H = frame_embeddings(backend_name, model, wav, args.device, args.layer)  # (T, D)
                B = blocks_mean(H, num_samples=wav.shape[-1], sr=sr,
                                block_sec=args.block_sec, block_hop=args.block_hop)
                np.save(dst, B.numpy().astype(np.float32))
            except Exception as e:
                print(f"[WARN] extract/save fail: {p} | {e}")
                continue

    print(f"[DONE] Embeddings saved under: {args.out_dir}")


if __name__ == "__main__":
    main()
