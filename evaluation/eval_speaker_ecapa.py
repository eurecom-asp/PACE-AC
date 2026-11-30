"""ECAPA embedding extraction and cosine similarity for fixed6."""
from typing import List

import torch
import torchaudio


try:
    from speechbrain.inference.speaker import SpeakerRecognition
except ImportError:
    from speechbrain.pretrained import SpeakerRecognition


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


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sum(a * b).item())
