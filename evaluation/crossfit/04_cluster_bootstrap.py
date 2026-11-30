#!/usr/bin/env python3
from __future__ import annotations
import argparse
import numpy as np, pandas as pd

def interval(v):
    x=np.asarray(v,float)
    return float(np.mean(x)),float(np.quantile(x,.025)),float(np.quantile(x,.975))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--scores",required=True)
    ap.add_argument("--condition-col",default="condition")
    ap.add_argument("--cluster-col",default="source_speaker")
    ap.add_argument("--metrics",required=True,help="comma-separated existing columns")
    ap.add_argument("--reps",type=int,default=10000)
    ap.add_argument("--seed",type=int,default=20260814)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    df=pd.read_csv(a.scores)
    metrics=[m for m in a.metrics.split(",") if m in df.columns]
    if not metrics: raise RuntimeError("No requested metrics found")
    clusters=df[a.cluster_col].dropna().astype(str).unique()
    by={c:df[df[a.cluster_col].astype(str)==c] for c in clusters}
    rng=np.random.default_rng(a.seed)
    conds=list(df[a.condition_col].dropna().unique())
    vals={(c,m):[] for c in conds for m in metrics}
    for _ in range(a.reps):
        draw=rng.choice(clusters,size=len(clusters),replace=True)
        b=pd.concat([by[c] for c in draw],ignore_index=True)
        for c in conds:
            g=b[b[a.condition_col]==c]
            for m in metrics:
                vals[(c,m)].append(float(g[m].mean()))
    rows=[]
    for (c,m),v in vals.items():
        est,lo,hi=interval(v)
        rows.append({"condition":c,"metric":m,"estimate":est,"ci95_low":lo,"ci95_high":hi})
    z=pd.DataFrame(rows)
    z.to_csv(a.out,index=False)
    print(z.to_string(index=False))
if __name__=="__main__":
    main()
