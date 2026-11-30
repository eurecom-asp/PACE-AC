# matcher.py
# -*- coding: utf-8 -*-

from pathlib import Path
from typing import List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from torch import Tensor

from hifigan.models import Generator as HiFiGAN
from hifigan.utils import AttrDict
from wavlm.WavLM import WavLM
import numpy as np


def generate_matrix_from_index(index: int, length: int = 25) -> np.ndarray:
    """Return a one-hot vector selecting an encoder layer."""
    vec = np.zeros(length, dtype=float)
    if 0 <= index < length:
        vec[index] = 1.0
    return vec


def _safe_loudness_db(wav_1d: torch.Tensor, sr: int) -> float:
    """Use RMS dBFS for signals too short for gated loudness."""
    try:
        min_gate = int(0.4 * sr)
        if wav_1d.numel() >= min_gate:
            L = torchaudio.functional.loudness(wav_1d.unsqueeze(0), sr)  # (channels,) LUFS
            return float(L.mean().item())
        else:
            rms = wav_1d.pow(2).mean().sqrt().clamp_min(1e-8)
            return float(20.0 * torch.log10(rms).item())
    except Exception:
        rms = wav_1d.pow(2).mean().sqrt().clamp_min(1e-8)
        return float(20.0 * torch.log10(rms).item())


def fast_cosine_dist(source_feats: Tensor, matching_pool: Tensor, device: str = "cpu") -> Tensor:
    """Pairwise cosine distances between two frame matrices."""
    source_feats = source_feats.to(device)
    matching_pool = matching_pool.to(device)

    source_norms = torch.norm(source_feats, p=2, dim=-1)  # (N1,)
    matching_norms = torch.norm(matching_pool, p=2, dim=-1)  # (N2,)


    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 <a,b>
    # => <a,b> = (||a||^2 + ||b||^2 - ||a-b||^2)/2
    l2 = torch.cdist(source_feats, matching_pool, p=2)  # (N1, N2)
    l2_sq = l2 ** 2
    dotprod = (source_norms[:, None] ** 2 + matching_norms[None, :] ** 2 - l2_sq) / 2.0
    denom = source_norms[:, None] * matching_norms[None, :]
    denom = denom.clamp_min(1e-8)
    cos_sim = dotprod / denom
    dists = 1.0 - cos_sim
    return dists


class KNeighborsVC(nn.Module):
    """Frozen WavLM frame extraction, nearest-neighbor retrieval and HiFi-GAN synthesis."""

    def __init__(
        self,
        wavlm: WavLM,
        hifigan: HiFiGAN,
        hifigan_cfg: AttrDict,
        device: str = "cuda",
        wavlm_layer: int = 6,
    ) -> None:
        """Configure the frozen encoder, synthesis backend, device and WavLM layer."""
        super().__init__()

        self.wavlm = wavlm.eval()
        self.hifigan = hifigan.eval()
        self.h = hifigan_cfg
        self.device = torch.device(device)
        self.sr = int(self.h.sampling_rate)

        self.hop_length = int(getattr(self.h, "hop_length", 320))


        self.num_layers = int(getattr(self.wavlm.cfg, "encoder_layers", 24))
        self.total_layers = self.num_layers + 1


        self.wavlm_layer = int(wavlm_layer)



        # w_vec = generate_matrix_from_index(self.wavlm_layer, length=self.total_layers)
        w_vec = generate_matrix_from_index(self.wavlm_layer, self.total_layers)

        w_tensor = torch.tensor(w_vec, dtype=torch.float32, device=self.device).view(-1, 1)

        self.register_buffer("weighting", w_tensor, persistent=False)

    # ----------------------

    # ----------------------
    def get_matching_set(
        self,
        wavs: List[Union[Path, Tensor]],
        weights: Tensor | None = None,
        vad_trigger_level: float = 7.0,
    ) -> Tensor:
        """Concatenate frame sequences from the reference recordings."""
        feats = []
        for p in wavs:
            feats.append(
                self.get_features(
                    p,
                    weights=self.weighting if weights is None else weights,
                    vad_trigger_level=vad_trigger_level,
                )
            )
        feats = torch.cat(feats, dim=0).cpu()
        return feats

    @torch.inference_mode()
    def vocode(self, c: Tensor) -> Tensor:
        """Synthesize a batch of frame sequences using HiFi-GAN."""
        y_g_hat = self.hifigan(c)
        y_g_hat = y_g_hat.squeeze(1)  # (B, T)
        return y_g_hat

    # ----------------------

    # ----------------------
    @torch.inference_mode()
    def get_features(
        self,
        path: Union[str, Path, Tensor],
        weights: Tensor | None = None,
        vad_trigger_level: float = 0.0,
    ) -> Tensor:
        """Extract a frame sequence from a path or waveform, optionally mixing encoder layers."""
        if weights is None:
            weights = self.weighting

        # ---- 1) load / resample ----
        if isinstance(path, (str, Path)):
            x, sr = torchaudio.load(str(path), normalize=True)  # (C, T)
        else:
            x = path
            sr = self.sr
            if x.dim() == 1:
                x = x[None, :]

        if x.size(0) > 1:
            x = x.mean(dim=0, keepdim=True)

        if sr != self.sr:
            x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=self.sr)
            sr = self.sr

        # ---- 2) VAD trim ----
        if vad_trigger_level and vad_trigger_level > 1e-3:
            transform = T.Vad(sample_rate=sr, trigger_level=vad_trigger_level)
            x_front_trim = transform(x)


            waveform_reversed = torch.flip(x_front_trim, (-1,))
            waveform_reversed_front_trim = transform(waveform_reversed)
            waveform_end_trim = torch.flip(waveform_reversed_front_trim, (-1,))
            x = waveform_end_trim

        wav_input_16khz = x.to(self.device)



        if torch.allclose(weights.to(self.device), self.weighting):

            feats = self.wavlm.extract_features(
                wav_input_16khz,
                output_layer=self.wavlm_layer,
                ret_layer_results=False,
            )[0]  # (1, T, D)
            features = feats.squeeze(0)  # (T, D)
        else:


            rep, layer_results = self.wavlm.extract_features(
                wav_input_16khz,
                output_layer=self.num_layers,
                ret_layer_results=True,
            )



            feats_per_layer = []
            for x_layer, _ in layer_results:
                # x_layer: (1, T, D)
                feats_per_layer.append(x_layer.squeeze(0))  # (T, D)
            feats_all = torch.stack(feats_per_layer, dim=0)  # (L, T, D)

            # weights: (L,1)  -> (L,1,1)
            w = weights.to(self.device).view(-1, 1, 1)
            features = (feats_all * w).sum(dim=0)  # (T, D)

        return features

    # ----------------------
    # kNN-VC main
    # ----------------------
    @torch.inference_mode()
    def match(
        self,
        query_seq: Tensor,
        matching_set: Tensor,
        synth_set: Tensor | None = None,
        topk: int = 4,
        tgt_loudness_db: float | None = -16.0,
        target_duration: float | None = None,
        device: str | None = None,
    ) -> Tensor:
        """Retrieve matching frames and synthesize the resulting sequence."""
        device = torch.device(device) if device is not None else self.device

        if synth_set is None:
            synth_set = matching_set.to(device)
        else:
            synth_set = synth_set.to(device)

        matching_set = matching_set.to(device)
        query_seq = query_seq.to(device)


        if target_duration is not None:
            target_samples = int(target_duration * self.sr)
            target_frames = target_samples / float(self.hop_length)
            scale_factor = target_frames / float(query_seq.shape[0])
            if scale_factor > 0:
                query_seq = (
                    F.interpolate(
                        query_seq.T.unsqueeze(0),  # (1, D, T)
                        scale_factor=scale_factor,
                        mode="linear",
                        align_corners=False,
                    )
                    .squeeze(0)
                    .T
                )


        dists = fast_cosine_dist(query_seq, matching_set, device=device)  # (N1, N2)
        best = dists.topk(k=topk, largest=False, dim=-1)  # indices: (N1,k)
        out_feats = synth_set[best.indices].mean(dim=1)  # (N1, D)


        y = self.vocode(out_feats.unsqueeze(0))  # (1, T)
        prediction = y.squeeze(0).cpu()


        if tgt_loudness_db is not None:
            src_loudness = _safe_loudness_db(prediction, self.sr)
            gain_db = float(tgt_loudness_db) - src_loudness
            pred_wav = torchaudio.functional.gain(prediction, gain_db)
        else:
            pred_wav = prediction

        return pred_wav
