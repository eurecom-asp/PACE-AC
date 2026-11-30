# -*- coding: utf-8 -*-
# scripts/03_learn_subspaces.py
import argparse, pandas as pd, numpy as np
from pathlib import Path
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_XY(emb_dir: Path, meta_csv: Path, split="train", label_col="gender"):
    df = pd.read_csv(meta_csv)
    df = df[df["split"] == split]
    Xs, Ys = [], []
    for _, r in df.iterrows():
        x = np.load(emb_dir / split / f"{r['utt_id']}.npy")  # (N,D)
        Xs.append(x)
        Ys.extend([r[label_col]] * len(x))
    X = np.concatenate(Xs, axis=0)  # (N,D)
    Y = np.array(Ys)
    return X, Y


def unit_vec(u):
    u = u.reshape(-1, 1)
    n = np.linalg.norm(u) + 1e-9
    return (u / n)


def orth(U):
    Q, _ = np.linalg.qr(U)
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", "--embedding-dir", type=Path, default=Path("embeddings"))
    ap.add_argument("--metadata", type=Path, default=Path("metadata.csv"))
    ap.add_argument("--r_gender", type=int, default=1)
    ap.add_argument("--r_nat", type=int, default=4)
    ap.add_argument("--out_dir", "--output-dir", type=Path, default=Path("subspaces"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)


    Xg, Yg = load_XY(args.emb_dir, args.metadata, split="train", label_col="gender")

    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    lda.fit(Xg, Yg)
    u = lda.coef_.ravel()
    U_gender = unit_vec(u)[:, :1]  # (D,1)
    np.save(args.out_dir / "U_gender.npy", U_gender)
    del Xg, Yg, lda


    Xn, Yn = load_XY(args.emb_dir, args.metadata, split="train", label_col="accent")
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    Yoh = enc.fit_transform(Yn[:, None])
    scaler = StandardScaler().fit(Xn)
    Xn_z = scaler.transform(Xn)
    pls = PLSRegression(n_components=args.r_nat)
    pls.fit(Xn_z, Yoh)
    U_nat = pls.x_weights_[:, :args.r_nat]  # (D, r_nat)
    U_nat = orth(U_nat)

    U_nat = U_nat - U_gender @ (U_gender.T @ U_nat)
    U_nat = orth(U_nat)
    np.save(args.out_dir / "U_nat.npy", U_nat)

    np.save(args.out_dir / "scaler_mean.npy", scaler.mean_)
    np.save(args.out_dir / "scaler_scale.npy", scaler.scale_)
    print("Saved U_gender, U_nat and scaler.")


if __name__ == "__main__":
    main()
