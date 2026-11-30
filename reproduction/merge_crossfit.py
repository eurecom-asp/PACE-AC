#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument("--crossfit-dir",required=True,type=Path);a=p.parse_args()
    for method,filename,count in [("pace_full","pairs_full.csv",5000),("noedit_resynthesis","pairs_no_knn.csv",1000)]:
        frames=[]
        for f in range(4):
            d=pd.read_csv(a.crossfit_dir/f"fold{f}"/method/filename);d["fold"]=f;frames.append(d)
        d=pd.concat(frames,ignore_index=True)
        if len(d)!=count:raise RuntimeError(f"{method}: expected {count}, got {len(d)}")
        d.to_csv(a.crossfit_dir/f"{method}_pairs.csv",index=False)
if __name__=="__main__":main()
