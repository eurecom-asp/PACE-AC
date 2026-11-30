#!/usr/bin/env python3
# -*- coding: utf-8 -*-



import os
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio
from wavlm.WavLM import WavLM, WavLMConfig
from matcher import KNeighborsVC


from hifigan.models import Generator as HiFiGAN
from hifigan.utils import AttrDict


def _check_load(result, name):
    if result.missing_keys or result.unexpected_keys:
        print(f"[{name}] missing keys={result.missing_keys}; unexpected keys={result.unexpected_keys}", file=sys.stderr)
    if result.missing_keys:
        raise RuntimeError(f"{name} checkpoint is incomplete; refusing random parameters")

def _unwrap_sd(p: Path):
    sd = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        if "model" in sd and isinstance(sd["model"], dict):
            sd = sd["model"]
        elif "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]

    return {re.sub(r"^(module\.|wavlm\.|w2v_model\.)", "", k): v for k, v in sd.items()}


def _save_with_limiter(y: torch.Tensor, sr: int, out_path: Path, target_db=-1.0):
    """Save mono audio with peak level normalized to the requested dBFS."""
    if y.dim() == 3 and y.size(1) == 1:
        y = y[:, 0, :]
    elif y.dim() == 3 and y.size(2) == 1:
        y = y[:, :, 0]
    if y.dim() == 2:
        y = y.squeeze(0)

    y = y.detach().cpu()
    peak = float(y.abs().max())
    if peak > 1e-6:
        # -1 dBFS ≈ 0.891 (10^(-1/20))
        scale = 10.0 ** (target_db / 20.0)
        y = scale * (y / peak)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(out_path), y.unsqueeze(0), sr)


def build_wavlm(device: torch.device):
    """Load the local WavLM-Large checkpoint and its embedded configuration."""
    ROOT = Path(__file__).resolve().parent  # .../UOT_VCTK_new/..
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


    from wavlm.WavLM import WavLM, WavLMConfig

    ckpt = Path(os.environ.get("PACE_WAVLM_CKPT", str(ROOT / "checkpoints" / "WavLM-Large.pt")))
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing WavLM checkpoint: {ckpt}")
    try:
        raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and "cfg" in raw and "model" in raw:
            cfg = WavLMConfig(raw["cfg"])
            m = WavLM(cfg)
            _check_load(m.load_state_dict(raw["model"], strict=False), "WavLM")
        else:
            cfg = WavLMConfig({
                "encoder_layers": 24,
                "encoder_embed_dim": 1024,
                "encoder_ffn_embed_dim": 4096,
                "encoder_attention_heads": 16
            })
            m = WavLM(cfg)
            _check_load(m.load_state_dict(_unwrap_sd(ckpt), strict=False), "WavLM")
    except Exception:
        cfg = WavLMConfig({
            "encoder_layers": 24,
            "encoder_embed_dim": 1024,
            "encoder_ffn_embed_dim": 4096,
            "encoder_attention_heads": 16
        })
        m = WavLM(cfg)
        _check_load(m.load_state_dict(_unwrap_sd(ckpt), strict=False), "WavLM")
    m = m.to(device).eval()
    print("[WavLM] ready (Large, 1024-d).")
    return m


def build_hifigan(ckpt_path: Path, cfg_path: Path, device: torch.device):
    with open(cfg_path, "r") as f:
        h = AttrDict(json.load(f))
    g = HiFiGAN(h).to(device)
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "generator" in sd:
        sd = sd["generator"]
    _check_load(g.load_state_dict(sd, strict=False), "HiFi-GAN")
    g.eval()

    try:
        g.remove_weight_norm()
        print("[HiFiGAN] Removing weight norm...  ok")
    except Exception:
        print("[HiFiGAN] remove_weight_norm() skipped.")

    try:
        print("[HiFiGAN] lin_pre.in_features =", g.lin_pre.in_features, "| expect 1024")
    except Exception:
        pass
    return g, h
