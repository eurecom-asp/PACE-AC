#!/usr/bin/env python3
"""Score matched PACE-AC conversion receipts using local frozen evaluators."""

import argparse
import hashlib
import json
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import (
    eval_preservation as p,
    eval_accent as ac,
    eval_speaker_ecapa as sp,
)
from transformers import pipeline
import whisper
import importlib.metadata as md


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        required=True,
        type=Path,
        help="Parent of named variant directories",
    )
    parser.add_argument("--arms", nargs="+", default=list("ABCDE"))
    parser.add_argument("--whisper-checkpoint", required=True, type=Path)
    parser.add_argument("--accent-snapshot", required=True, type=Path)
    parser.add_argument("--ecapa-snapshot", required=True, type=Path)
    parser.add_argument(
        "--out-dir", required=True, type=Path, help="New evaluation output directory"
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    dev = args.device
    if torch.device(dev).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    ck = args.whisper_checkpoint
    ev = args.out_dir
    ev.mkdir(parents=True, exist_ok=False)
    if (
        hashlib.sha256(ck.read_bytes()).hexdigest()
        != whisper._MODELS["base"].split("/")[-2]
    ):
        raise ValueError("Whisper checkpoint differs from the official base checkpoint")
    asr = p.WhisperASR(str(ck), device=dev)
    if not p.HAS_RESEMBLYZER:
        raise RuntimeError(p.RESEMBLYZER_IMPORT_ERR)
    resem = p.VoiceEncoder(device=dev)
    accent = args.accent_snapshot.resolve()
    ecapa = args.ecapa_snapshot.resolve()
    verifier = sp.SpeakerRecognition.from_hparams(
        source=str(ecapa),
        overrides={"pretrained_path": str(ecapa)},
        savedir=str(ev / "ecapa"),
        run_opts={"device": dev},
    )
    clf = pipeline("audio-classification", model=str(accent), device=torch.device(dev))

    def seed(key):
        value = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
        torch.manual_seed(value)
        np.random.seed(value)
        random.seed(value)

    @lru_cache(maxsize=32)
    def representation(path, key):
        seed(key)
        txt = asr.transcribe_path(path)
        res = resem.embed_utterance(p.preprocess_wav(path))
        ec = sp.embed_batch(
            verifier, [sp.load_audio_16k_mono(path)], torch.device(dev)
        )[0].cpu()
        return txt, res, ec

    meta = {
        "accent_revision": accent.name,
        "ecapa_revision": ecapa.name,
        "id2label": clf.model.config.id2label,
        "whisper_sha256": whisper._MODELS["base"].split("/")[-2],
        "ecapa_batch_size": 1,
        "accent_max_seconds": 12,
        "whisper_language": "en",
        "versions": {
            k: md.version(k)
            for k in [
                "openai-whisper",
                "pystoi",
                "jiwer",
                "Resemblyzer",
                "speechbrain",
                "transformers",
                "huggingface-hub",
                "torch",
                "POT",
                "scipy",
                "numpy",
            ]
        },
        "device": dev,
    }
    import scipy
    import ot

    meta["versions"].update(
        scipy=scipy.__version__,
        POT=ot.__version__,
        numpy=np.__version__,
        torch=torch.__version__,
    )
    (ev / "evaluators.json").write_text(json.dumps(meta, indent=2))
    fout = ev / "metrics.jsonl"
    count = 0
    with fout.open("x", buffering=1) as f:
        for arm in args.arms:
            folder = args.runs_root / arm
            rows = [
                json.loads(l)
                for l in (folder / "conversions.jsonl").read_text().splitlines()
            ]
            for r in rows:
                if not r["generation_success"]:
                    continue
                start = time.perf_counter()
                src, cv = r["src_wav"], r["output"]
                txt, rs, ec = representation(src, r["utt_id"])
                pred, rc, es = representation(cv, r["utt_id"] + "/" + r["tgt_acc"])
                stoi, err = p.compute_stoi_safe(src, cv)
                if err:
                    raise RuntimeError(f"STOI failed for {cv}: {err}")
                target, prob, _ = ac.infer_one(clf, 6, cv, r["tgt_acc"], 12)
                score = dict(
                    variant=arm,
                    utt_id=r["utt_id"],
                    tgt_acc=r["tgt_acc"],
                    ref_txt=txt,
                    hyp_txt=pred,
                    WER=p.jiwer_wer(txt, pred),
                    CER=p.jiwer_cer(txt, pred),
                    STOI=stoi,
                    ECAPA_SIM=sp.cosine(ec, es),
                    Resemblyzer_SIM=p.cosine(rs, rc),
                    AccentAccuracy=int(target == ac.canonicalize_accent_label(r["tgt_acc"])),
                    TargetProb=prob,
                    predicted_accent=target,
                    evaluation_s=time.perf_counter() - start,
                )
                f.write(json.dumps(score, allow_nan=False) + "\n")
                count += 1
                if count % 40 == 0:
                    print("scored", count, flush=True)


if __name__ == "__main__":
    main()
