"""Six-way target-accent classification and target probability."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torchaudio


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
