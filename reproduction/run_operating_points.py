#!/usr/bin/env python3
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uot_options import add_solver_options, solver_arguments

def main():
    p=argparse.ArgumentParser();p.add_argument("--profile",required=True,choices=["historical-v4","manuscript"]);p.add_argument("--jobs",type=Path,default=ROOT/"protocols/jobs_full.csv");p.add_argument("--wav-root",type=Path,required=True);p.add_argument("--bank-dir",type=Path,required=True);p.add_argument("--basis",type=Path,required=True);p.add_argument("--out-dir",type=Path,required=True);p.add_argument("--device",default="cuda");p.add_argument("--max-jobs",type=int,default=0)
    add_solver_options(p)
    a=p.parse_args()
    legacy=a.profile=="historical-v4"; alpha=.4 if legacy else 1.;space="full" if legacy else "accent"
    settings=[("stage1_only","no_knn",alpha,0.,space),("reference_replacement","full",alpha,1.,space)]
    for g in [.3,.5,.7]:
        settings += [(f"controlled_fusion_g{g}","full",alpha,g,space),(f"stage2_only_g{g}","no_uot",0.,g,space)]
        if legacy:settings.append((f"full_space_uot_g{g}","full_space_uot",.6,g,"full"))
        else:settings.append((f"original_wavlm_retrieval_g{g}","full",alpha,g,"full"))
    for name,ex,al,g,sp in settings:
        cmd=[sys.executable,str(ROOT/"run_pace_ac.py"),"--profile",a.profile,"--experiment",ex,"--jobs_csv",str(a.jobs),"--wav-root",str(a.wav_root),"--bank_dir",str(a.bank_dir),"--U_nat",str(a.basis),"--out_root",str(a.out_dir/name),"--alpha_n",str(al),"--hard_blend_gamma",str(g),"--topk","4","--retrieval-space",sp,"--device",a.device,"--max_jobs",str(a.max_jobs),*solver_arguments(a)]; print(cmd,flush=True);subprocess.run(cmd,check=True)
if __name__=="__main__":main()
