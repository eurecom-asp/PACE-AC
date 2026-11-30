#!/usr/bin/env python3
"""Single-utterance wrapper around the archived batch conversion path."""
import argparse, csv, subprocess, sys
from pathlib import Path
from uot_options import add_solver_options, solver_arguments

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--target-accent",required=True,choices=["arabic","chinese","hindi","korean","spanish","vietnamese","mandarin"])
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--profile",required=True,choices=["historical-v4","manuscript"])
    p.add_argument("--bank-dir",type=Path,required=True)
    p.add_argument("--basis",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    add_solver_options(p)
    a=p.parse_args()
    a.out_dir.mkdir(parents=True,exist_ok=True)
    jobs=a.out_dir/"jobs.csv"
    with jobs.open("x",newline="") as f:
        w=csv.writer(f);w.writerow(["src_wav","tgt_acc","src_acc","utt_id"])
        w.writerow([str(a.source.resolve()),"chinese" if a.target_accent=="mandarin" else a.target_accent,"",a.source.stem])
    subprocess.run([sys.executable,str(Path(__file__).resolve().parent/"run_pace_ac.py"),"--profile",a.profile,"--experiment","full","--jobs_csv",str(jobs),"--bank_dir",str(a.bank_dir),"--U_nat",str(a.basis),"--out_root",str(a.out_dir),"--device",a.device,*solver_arguments(a)],check=True)

if __name__=="__main__": main()
