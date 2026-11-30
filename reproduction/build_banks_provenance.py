#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build per-accent reservoirs while tracking the source of each retained frame."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch


from pace_ac.retrieval import KNeighborsVC
from pace_ac.synthesis import build_wavlm, build_hifigan


# ------------------------
# Reservoir sampler
# ------------------------
class Reservoir:
    """
    Same reservoir algorithm as the original builder, with aligned
    speaker/utterance provenance stored for every reservoir slot.
    No additional RNG calls are introduced.
    """

    def __init__(self, capacity: int, dim: int):
        self.capacity = int(capacity)
        self.dim = int(dim)

        self.buf = np.zeros(
            (self.capacity, self.dim),
            dtype=np.float32,
        )

        self.speaker_buf = np.empty(
            self.capacity,
            dtype=object,
        )
        self.utt_buf = np.empty(
            self.capacity,
            dtype=object,
        )
        self.wav_buf = np.empty(
            self.capacity,
            dtype=object,
        )

        self.speaker_buf[:] = ""
        self.utt_buf[:] = ""
        self.wav_buf[:] = ""

        self.n_seen = 0

    def add_many(
        self,
        X: np.ndarray,
        speaker: str,
        utt_id: str,
        wav_path: str,
    ):
        """
        EXACT same reservoir replacement rule as original.
        Metadata follows whichever feature occupies each slot.
        """

        if X.size == 0:
            return

        assert X.shape[1] == self.dim

        for i in range(X.shape[0]):

            v = X[i]

            if self.n_seen < self.capacity:

                j = self.n_seen

                self.buf[j] = v
                self.speaker_buf[j] = str(speaker)
                self.utt_buf[j] = str(utt_id)
                self.wav_buf[j] = str(wav_path)

                self.n_seen += 1

            else:

                j = np.random.randint(
                    0,
                    self.n_seen + 1,
                )

                if j < self.capacity:

                    self.buf[j] = v
                    self.speaker_buf[j] = str(speaker)
                    self.utt_buf[j] = str(utt_id)
                    self.wav_buf[j] = str(wav_path)

                self.n_seen += 1

    def get_all(self) -> np.ndarray:

        n = min(
            self.n_seen,
            self.capacity,
        )

        return self.buf[:n].copy()

    def get_meta(self) -> pd.DataFrame:

        n = min(
            self.n_seen,
            self.capacity,
        )

        return pd.DataFrame({
            "bank_index": np.arange(
                n,
                dtype=np.int64,
            ),
            "speaker": self.speaker_buf[:n],
            "utt_id": self.utt_buf[:n],
            "wav_path": self.wav_buf[:n],
        })


# ------------------------
# Helper: energy-based frame filtering
# ------------------------
def select_frames_for_bank(
    Z: np.ndarray,
    per_utt_cap: int,
    min_energy_quantile: float = 0.2,
) -> np.ndarray:
    """Drop nonfinite frames, filter the lowest feature-norm quantile and sample up to the utterance cap."""
    if Z.ndim != 2 or Z.shape[0] == 0:
        return np.zeros((0, Z.shape[-1]), dtype=np.float32)


    mask_finite = np.isfinite(Z).all(axis=1)
    Z = Z[mask_finite]
    if Z.shape[0] == 0:
        return np.zeros((0, Z.shape[-1]), dtype=np.float32)


    norms = np.linalg.norm(Z, axis=1)

    if not np.any(norms > 0):
        return np.zeros((0, Z.shape[-1]), dtype=np.float32)

    q = float(min_energy_quantile)
    if 0.0 < q < 1.0:
        thr = float(np.quantile(norms, q))
        energy_mask = norms >= thr
        Z = Z[energy_mask]
        if Z.shape[0] == 0:
            return np.zeros((0, Z.shape[-1]), dtype=np.float32)


    if per_utt_cap > 0 and Z.shape[0] > per_utt_cap:
        idx = np.random.choice(Z.shape[0], size=per_utt_cap, replace=False)
        Z = Z[idx]

    return Z.astype(np.float32)


# ------------------------
# CLI
# ------------------------
def parse_args():
    ap = argparse.ArgumentParser("Build accent/nationality banks using KNN-VC features")
    ap.add_argument("--metadata", type=Path, required=True,
                    help="Metadata CSV with path and label columns")
    ap.add_argument("--wav_root", type=Path, required=True,
                    help="Audio root for relative metadata paths")
    ap.add_argument("--out_dir", type=Path, required=True,
                    help="Directory for bank_nat_<label>.npy")

    ap.add_argument("--label_col", type=str, default="accent",
                    help="Metadata label column")
    ap.add_argument("--label_topk", type=int, default=999,
                    help="Keep the most frequent label groups")

    ap.add_argument("--proto_per_attr", type=int, default=50000,
                    help="Reservoir capacity per label")
    ap.add_argument("--per_utt_cap", type=int, default=20,
                    help="Maximum frames sampled from each utterance")
    ap.add_argument("--min_energy_quantile", type=float, default=0.25,
                    help="Drop the lowest feature-norm quantile within each utterance")

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=1234)

    return ap.parse_args()


# ------------------------
# main
# ------------------------
def main():
    args = parse_args()
    np.random.seed(args.seed)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)


    df = pd.read_csv(args.metadata)
    if "path" not in df.columns:
        raise RuntimeError("Metadata must contain a path column relative to the audio root.")
    if args.label_col not in df.columns:
        raise RuntimeError(f"Missing metadata column: {args.label_col!r}")

    df = df.dropna(subset=[args.label_col, "path"]).copy()

    if "split" in df.columns:
        df = df[df["split"].astype(str) == "train"].copy()


    vc = df[args.label_col].value_counts()
    labels_all = list(vc.index)
    if args.label_topk > 0 and len(labels_all) > args.label_topk:
        keep_labels = set(labels_all[: args.label_topk])
    else:
        keep_labels = set(labels_all)

    print(f"[INFO] Total labels in metadata : {len(labels_all)}")
    print(f"[INFO] Using top-{len(keep_labels)} labels from column '{args.label_col}':")
    for lb in labels_all[: len(keep_labels)]:
        print(f"        {lb:15s}  count={vc[lb]}")

    df = df[df[args.label_col].isin(keep_labels)].reset_index(drop=True)


    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[CFG] device = {device}")


    wavlm = build_wavlm(device)

    this_dir = Path(__file__).resolve().parents[1]
    hifigan_ckpt = Path(os.environ.get("PACE_HIFIGAN_CKPT", str(this_dir / "checkpoints/prematch_g_02500000.pt")))
    hifigan_cfg  = this_dir / "hifigan" / "config_v1_wavlm.json"
    vocoder, hcfg = build_hifigan(hifigan_ckpt, hifigan_cfg, device)

    knn = KNeighborsVC(wavlm=wavlm, hifigan=vocoder, hifigan_cfg=hcfg, device=device)
    print("[INFO] KNeighborsVC ready. Start building banks ...")


    pools: Dict[str, Reservoir] = {}
    dim_feat: int | None = None


    grouped = df.groupby(args.label_col)
    total_utts = len(df)
    done_utts = 0

    for label, g in grouped:
        print(f"\n[ATTR] label = {label!r}  (n_utts={len(g)})")
        for _, row in g.iterrows():
            done_utts += 1
            rel_path = str(row["path"])
            wav_path = args.wav_root / rel_path

            if not wav_path.exists():
                print(f"[WARN] missing wav: {wav_path}")
                continue


            try:
                Z = knn.get_features(str(wav_path))  # (T, D) Tensor
                Z = Z.detach().cpu().numpy().astype(np.float32)
            except Exception as e:
                print(f"[WARN] get_features failed on {wav_path}: {e}")
                continue

            if Z.ndim != 2 or Z.shape[0] == 0:
                continue

            if dim_feat is None:
                dim_feat = Z.shape[1]

                for lb in keep_labels:
                    pools[lb] = Reservoir(args.proto_per_attr, dim_feat)


            Z_sel = select_frames_for_bank(
                Z,
                per_utt_cap=args.per_utt_cap,
                min_energy_quantile=args.min_energy_quantile,
            )
            if Z_sel.shape[0] == 0:
                continue

            pools[label].add_many(
                Z_sel,
                speaker=str(row.get("speaker", "")),
                utt_id=str(row.get("utt_id", "")),
                wav_path=str(wav_path),
            )

            if done_utts % 200 == 0:
                print(f"[PROG] processed {done_utts}/{total_utts} utts ...")


    n_written = 0
    for label in sorted(keep_labels):
        pool = pools.get(label, None)
        if pool is None or pool.n_seen == 0:
            print(f"[WARN] label={label!r} has no atoms, skip.")
            continue
        atoms = pool.get_all()
        out_path = out_dir / f"bank_nat_{label}.npy"
        np.save(out_path, atoms.astype(np.float32))

        prov = pool.get_meta()

        prov_path = (
            out_dir
            / f"bank_nat_{label}.provenance.csv"
        )

        prov.to_csv(
            prov_path,
            index=False,
        )

        print(
            f"[OK] wrote {out_path} "
            f"shape={atoms.shape}"
        )

        print(
            f"[OK] wrote {prov_path} "
            f"rows={len(prov)} "
            f"speakers={prov['speaker'].nunique()}"
        )
        n_written += 1

    print(f"\n[DONE] wrote banks for {n_written} labels into {out_dir}")
    if n_written == 0:
        print("[WARN] no bank_nat_*.npy generated; please check metadata / paths / filters.")


if __name__ == "__main__":
    main()
