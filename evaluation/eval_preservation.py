#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Evaluate content, acoustic quality and speaker similarity using frozen encoders."""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torchaudio
import whisper
from jiwer import wer as jiwer_wer, cer as jiwer_cer
from jiwer import Compose, ToLowerCase, RemoveMultipleSpaces, Strip, RemovePunctuation

# STOI
from pystoi import stoi

# Resemblyzer (optional)
try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    HAS_RESEMBLYZER = True
    RESEMBLYZER_IMPORT_ERR = ""
except Exception as e:
    VoiceEncoder = None
    preprocess_wav = None
    HAS_RESEMBLYZER = False
    RESEMBLYZER_IMPORT_ERR = f"{type(e).__name__}:{e}"

# WavLM
from wavlm.WavLM import WavLM, WavLMConfig


# ---------------- Text Normalization ----------------
TEXT_NORM = Compose([
    ToLowerCase(),
    RemovePunctuation(),
    RemoveMultipleSpaces(),
    Strip(),
])


# ---------------- Audio utils ----------------
def load_audio_16k_mono(path):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
        sr = 16000
    return wav.squeeze(0).cpu().numpy(), sr


def compute_stoi_safe(ref_path, hyp_path, min_samples=1600):
    """Compute STOI after mono resampling and common-length cropping, returning an error for invalid inputs."""
    try:
        ref, sr1 = load_audio_16k_mono(ref_path)
        hyp, sr2 = load_audio_16k_mono(hyp_path)

        if sr1 != 16000 or sr2 != 16000:
            return np.nan, "bad_sr"

        if len(ref) == 0 or len(hyp) == 0:
            return np.nan, "empty"

        if not np.isfinite(ref).all() or not np.isfinite(hyp).all():
            return np.nan, "nonfinite"

        L = min(len(ref), len(hyp))
        if L < min_samples:
            return np.nan, f"too_short:{L}"

        ref = ref[:L]
        hyp = hyp[:L]

        if np.max(np.abs(ref)) < 1e-8 or np.max(np.abs(hyp)) < 1e-8:
            return np.nan, "near_silence"

        val = float(stoi(ref, hyp, 16000, extended=False))
        if not np.isfinite(val):
            return np.nan, "stoi_nan"

        return val, ""

    except Exception as e:
        return np.nan, f"exception:{type(e).__name__}:{e}"


# ---------------- Whisper ASR ----------------
class WhisperASR:
    def __init__(self, model_size="base", device="cuda"):
        self.model = whisper.load_model(model_size, device=device)
        self.device = device

    def transcribe_path(self, wav):
        out = self.model.transcribe(wav, language="en")
        return TEXT_NORM(out["text"])


# ---------------- MCD ----------------
def compute_mcd(mfcc1, mfcc2):
    """
    mfcc1, mfcc2: shape (T, D)
    """
    min_len = min(len(mfcc1), len(mfcc2))
    mfcc1 = mfcc1[:min_len]
    mfcc2 = mfcc2[:min_len]

    diff = mfcc1 - mfcc2
    sq = np.sum(diff ** 2, axis=1)
    mcd = np.mean(10.0 / np.log(10) * np.sqrt(2 * sq))
    return float(mcd)


# ---------------- WavLM Embedding ----------------
def _unwrap_sd(p: Path):
    raw = torch.load(str(p), map_location="cpu")
    if "model" in raw:
        return raw["model"]
    if "state_dict" in raw:
        return raw["state_dict"]
    return raw


def load_wavlm(ckpt_path, device="cuda"):
    cfg = WavLMConfig({
        "encoder_layers": 24,
        "encoder_embed_dim": 1024,
        "encoder_ffn_embed_dim": 4096,
        "encoder_attention_heads": 16,
    })
    model = WavLM(cfg)
    sd = _unwrap_sd(ckpt_path)
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


@torch.inference_mode()
def wavlm_embed(model, wav_path, device="cuda"):
    wav, sr = torchaudio.load(str(wav_path))
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)

    wav = wav.to(device)
    feats = model.extract_features(wav)[0].squeeze(0)  # (T, 1024)
    return feats.mean(0).cpu().numpy()


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))



def eval_all(pairs_csv, whisper_size, wavlm_ckpt):
    df = pd.read_csv(pairs_csv)
    print(f"[INFO] evaluating {len(df)} pairs")


    asr = WhisperASR(whisper_size, device="cuda")
    wavlm = load_wavlm(wavlm_ckpt, device="cuda")

    resem = None
    if HAS_RESEMBLYZER:
        try:
            resem = VoiceEncoder(device="cuda")
            print("[INFO] Resemblyzer loaded.")
        except Exception as e:
            resem = None
            print(f"[WARN] failed to init Resemblyzer: {type(e).__name__}:{e}")
    else:
        print(f"[WARN] Resemblyzer unavailable: {RESEMBLYZER_IMPORT_ERR}")


    mfcc_tf = torchaudio.transforms.MFCC(
        sample_rate=16000,
        n_mfcc=13,
        melkwargs={
            "n_fft": 1024,
            "hop_length": 256,
            "win_length": 1024,
            "n_mels": 128,
            "center": True,
            "power": 2.0,
        },
    )

    rows = []

    for idx, row in df.iterrows():
        src = str(row["src_wav"])
        cv = str(row["cv_wav"])

        rec = {"src_wav": src, "cv_wav": cv}

        # --- ASR (WER/CER) ---
        try:
            ref = asr.transcribe_path(src)
            hyp = asr.transcribe_path(cv)

            rec["ref_txt"] = ref
            rec["hyp_txt"] = hyp
            rec["wer"] = jiwer_wer(ref, hyp)
            rec["cer"] = jiwer_cer(ref, hyp)
            rec["asr_err"] = ""

        except Exception as e:
            rec["ref_txt"] = None
            rec["hyp_txt"] = None
            rec["wer"] = None
            rec["cer"] = None
            rec["asr_err"] = f"{type(e).__name__}:{e}"

        # --- MCD ---
        try:
            wav1, sr1 = torchaudio.load(src)
            wav2, sr2 = torchaudio.load(cv)

            if sr1 != 16000:
                wav1 = torchaudio.functional.resample(wav1, sr1, 16000)
            if sr2 != 16000:
                wav2 = torchaudio.functional.resample(wav2, sr2, 16000)

            mfcc1 = mfcc_tf(wav1)[0].transpose(0, 1)  # (T, 13)
            mfcc2 = mfcc_tf(wav2)[0].transpose(0, 1)  # (T, 13)

            rec["mcd"] = compute_mcd(mfcc1.numpy(), mfcc2.numpy())
            rec["mcd_err"] = ""

        except Exception as e:
            rec["mcd"] = None
            rec["mcd_err"] = f"{type(e).__name__}:{e}"

        # --- STOI ---
        stoi_val, stoi_err = compute_stoi_safe(src, cv, min_samples=1600)
        rec["stoi"] = stoi_val
        rec["stoi_err"] = stoi_err

        # --- Speaker similarity: WavLM ---
        try:
            emb1 = wavlm_embed(wavlm, src)
            emb2 = wavlm_embed(wavlm, cv)
            rec["secs_wavlm"] = cosine(emb1, emb2)
            rec["secs_wavlm_err"] = ""
        except Exception as e:
            rec["secs_wavlm"] = None
            rec["secs_wavlm_err"] = f"{type(e).__name__}:{e}"

        # --- Speaker similarity: Resemblyzer ---
        if resem is None:
            rec["secs_resem"] = None
            rec["secs_resem_err"] = (
                f"disabled:{RESEMBLYZER_IMPORT_ERR}" if not HAS_RESEMBLYZER else "disabled:init_failed"
            )
        else:
            try:
                r1 = resem.embed_utterance(preprocess_wav(src))
                r2 = resem.embed_utterance(preprocess_wav(cv))
                rec["secs_resem"] = cosine(r1, r2)
                rec["secs_resem_err"] = ""
            except Exception as e:
                rec["secs_resem"] = None
                rec["secs_resem_err"] = f"{type(e).__name__}:{e}"

        rows.append(rec)

        if (idx + 1) % 100 == 0:
            print(f"[INFO] processed {idx + 1}/{len(df)}")


    df_raw = pd.DataFrame(rows)
    raw_path = pairs_csv + ".metrics_raw.csv"
    df_raw.to_csv(raw_path, index=False)
    print("[OK] wrote:", raw_path)


    summary = {
        "n_rows": int(len(df_raw)),
        "n_wer": int(df_raw["wer"].notna().sum()),
        "n_cer": int(df_raw["cer"].notna().sum()),
        "n_mcd": int(df_raw["mcd"].notna().sum()),
        "n_stoi": int(df_raw["stoi"].notna().sum()),
        "n_secs_wavlm": int(df_raw["secs_wavlm"].notna().sum()),
        "n_secs_resem": int(df_raw["secs_resem"].notna().sum()),
        "has_resemblyzer": int(resem is not None),
        "resemblyzer_import_err": RESEMBLYZER_IMPORT_ERR,
        "n_all_metrics": int(
            df_raw[["wer", "cer", "mcd", "stoi", "secs_wavlm", "secs_resem"]].dropna().shape[0]
        ),
        "wer_mean": float(df_raw["wer"].mean(skipna=True)),
        "cer_mean": float(df_raw["cer"].mean(skipna=True)),
        "mcd_mean": float(df_raw["mcd"].mean(skipna=True)),
        "stoi_mean": float(df_raw["stoi"].mean(skipna=True)),
        "secs_wavlm_mean": float(df_raw["secs_wavlm"].mean(skipna=True)),
        "secs_resem_mean": float(df_raw["secs_resem"].mean(skipna=True)),
    }

    df_sum = pd.DataFrame([summary])
    sum_path = pairs_csv + ".metrics_summary.csv"
    df_sum.to_csv(sum_path, index=False)
    print("[OK] wrote:", sum_path)

    print(df_sum.T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-csv", required=True)
    ap.add_argument("--whisper-size", type=str, default="base")
    ap.add_argument("--wavlm-ckpt", type=Path, required=True)
    args = ap.parse_args()

    eval_all(args.pairs_csv, args.whisper_size, args.wavlm_ckpt)


if __name__ == "__main__":
    main()