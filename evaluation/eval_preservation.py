"""Whisper content, intelligibility and Resemblyzer metrics for fixed6."""
import numpy as np
import torch
import torchaudio
import whisper
from jiwer import wer as jiwer_wer, cer as jiwer_cer
from jiwer import Compose, ToLowerCase, RemoveMultipleSpaces, Strip, RemovePunctuation
from pystoi import stoi


try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    HAS_RESEMBLYZER = True
    RESEMBLYZER_IMPORT_ERR = ""
except Exception as e:
    VoiceEncoder = None
    preprocess_wav = None
    HAS_RESEMBLYZER = False
    RESEMBLYZER_IMPORT_ERR = f"{type(e).__name__}:{e}"


TEXT_NORM = Compose([
    ToLowerCase(),
    RemovePunctuation(),
    RemoveMultipleSpaces(),
    Strip(),
])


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


class WhisperASR:
    def __init__(self, model_size="base", device="cuda"):
        self.model = whisper.load_model(model_size, device=device)
        self.device = device

    def transcribe_path(self, wav):
        out = self.model.transcribe(wav, language="en")
        return TEXT_NORM(out["text"])


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
