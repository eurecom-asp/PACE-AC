#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ablation-friendly variant of learn_subspaces.py.

Adds one switch:
  --no_gender_decorrelation

so you can build the accent subspace with or without removing the gender direction.

Outputs:
  U_gender.npy
  U_nat.npy
  U_nat_raw.npy
  scaler_mean.npy
  scaler_scale.npy
  meta_subspace.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_ohe():
    """
    sklearn compatibility:
      newer versions: OneHotEncoder(sparse_output=False)
      older versions: OneHotEncoder(sparse=False)
    """
    try:
        return OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    except TypeError:
        return OneHotEncoder(sparse=False, handle_unknown="ignore")


def load_XY(emb_dir: Path, meta_csv: Path, split: str = "train", label_col: str = "gender"):
    df = pd.read_csv(meta_csv)
    if "split" in df.columns:
        df = df[df["split"].astype(str) == split]

    Xs, Ys = [], []
    for _, r in df.iterrows():
        x_path = emb_dir / split / f"{r['utt_id']}.npy"
        if not x_path.exists():
            continue
        x = np.load(x_path)  # (T, D)
        if x.ndim != 2 or x.shape[0] == 0:
            continue
        Xs.append(x)
        Ys.extend([r[label_col]] * len(x))

    if not Xs:
        raise RuntimeError(f"No usable embeddings found under {emb_dir / split} for label={label_col}")

    X = np.concatenate(Xs, axis=0).astype(np.float32)
    Y = np.asarray(Ys)
    return X, Y


def unit_vec(u: np.ndarray) -> np.ndarray:
    u = u.reshape(-1, 1).astype(np.float32)
    return u / (np.linalg.norm(u) + 1e-9)


def orth(U: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(U)
    return Q.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--r_gender", type=int, default=1)
    ap.add_argument("--r_nat", type=int, default=4)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--no_gender_decorrelation", action="store_true")
    ap.add_argument("--split", type=str, default="train")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ===== gender direction =====
    Xg, Yg = load_XY(args.emb_dir, args.metadata, split=args.split, label_col="gender")
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(Xg, Yg)
    u = lda.coef_.ravel()
    U_gender = unit_vec(u)[:, :1]
    np.save(args.out_dir / "U_gender.npy", U_gender)

    # ===== accent directions =====
    Xn, Yn = load_XY(args.emb_dir, args.metadata, split=args.split, label_col="accent")
    enc = make_ohe()
    Yoh = enc.fit_transform(Yn[:, None])

    scaler = StandardScaler().fit(Xn)
    Xn_z = scaler.transform(Xn)

    pls = PLSRegression(n_components=args.r_nat)
    pls.fit(Xn_z, Yoh)

    U_nat_raw = orth(pls.x_weights_[:, : args.r_nat])
    np.save(args.out_dir / "U_nat_raw.npy", U_nat_raw)

    if args.no_gender_decorrelation:
        U_nat = U_nat_raw
    else:
        U_nat = U_nat_raw - U_gender @ (U_gender.T @ U_nat_raw)
        U_nat = orth(U_nat)

    np.save(args.out_dir / "U_nat.npy", U_nat)
    np.save(args.out_dir / "scaler_mean.npy", scaler.mean_)
    np.save(args.out_dir / "scaler_scale.npy", scaler.scale_)

    meta = {
        "split": args.split,
        "r_gender": args.r_gender,
        "r_nat": args.r_nat,
        "gender_decorrelation": not args.no_gender_decorrelation,
        "n_gender_frames": int(Xg.shape[0]),
        "n_accent_frames": int(Xn.shape[0]),
        "accent_classes": sorted(list(map(str, np.unique(Yn)))),
    }
    (args.out_dir / "meta_subspace.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("[OK] wrote:", args.out_dir)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
