#!/usr/bin/env python3
"""Portable runner for the archived four-fold protocol; use fresh output directories."""
import os
import argparse, subprocess, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pace_ac.cli import add_solver_options, solver_arguments

def main():
    p=argparse.ArgumentParser();p.add_argument("--crossfit-dir",type=Path,required=True);p.add_argument("--wav-root",type=Path,required=True);p.add_argument("--emb-dir",type=Path,required=True);p.add_argument("--fold",type=int,choices=range(4),required=True);p.add_argument("--device",default="cuda");p.add_argument("--provenance",action="store_true");p.add_argument("--max-jobs",type=int,default=0)
    add_solver_options(p)
    a=p.parse_args()
    fd=a.crossfit_dir/f"fold{a.fold}";meta=fd/"metadata_train.csv";sub=fd/"subspaces_rnat4";bank=fd/"banks_knn_p50000_c20_q025"
    def run(script,*args):
        cmd=[sys.executable,str(ROOT/script),*map(str,args)];print(cmd,flush=True);subprocess.run(cmd,check=True)
    if not (sub/"U_nat.npy").is_file():run("scripts/learn_subspaces.py","--emb_dir",a.emb_dir,"--metadata",meta,"--out_dir",sub,"--r_nat",4)
    if not bank.is_dir():run("reproduction/build_banks_provenance.py" if a.provenance else "scripts/build_banks.py","--metadata",meta,"--wav_root",a.wav_root,"--out_dir",bank,"--label_col","accent","--label_topk",6,"--proto_per_attr",50000,"--per_utt_cap",20,"--min_energy_quantile",0.25,"--device",a.device,"--seed",1234)
    bs=list(bank.glob("bank_nat_*.npy"))
    if len(bs)!=6 or any(np.load(x,mmap_mode="r").shape!=(50000,1024) for x in bs):raise RuntimeError("Incomplete bank; verify train metadata and rebuild in a fresh directory")
    shared=["--bank_dir",bank,"--U_nat",sub/"U_nat.npy","--reg",.01,"--reg_m",.1,"--downsample",5,"--match_stride",5,"--topk",4,"--device",a.device,"--wav-root",a.wav_root,"--max_jobs",a.max_jobs,*solver_arguments(a)]
    run("pace_ac/runner.py","--profile","historical-v4","--experiment","full","--jobs_csv",fd/"jobs_eval.csv","--out_root",fd/"pace_full","--alpha_n",.4,"--hard_blend_gamma",.7,*shared)
    run("pace_ac/runner.py","--profile","historical-v4","--experiment","no_knn","--jobs_csv",fd/"jobs_unique_source.csv","--out_root",fd/"noedit_resynthesis","--alpha_n",0,"--hard_blend_gamma",0,*shared)
    if a.provenance:
        run("reproduction/retrieval_provenance.py","--experiment","full","--jobs_csv",fd/"jobs_eval.csv","--out_root",fd/"retrieval_provenance_trace","--alpha_n",.4,"--hard_blend_gamma",.7,"--hifigan_ckpt",Path(os.environ.get("PACE_HIFIGAN_CKPT",ROOT/"checkpoints/prematch_g_02500000.pt")),"--hifigan_cfg",ROOT/"hifigan/config_v1_wavlm.json",*shared)
if __name__=="__main__":main()
