#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd

def prepare(metadata, protocol_dir, out):
    meta=pd.read_csv(metadata)
    assert {"speaker","accent","split","utt_id","path"} <= set(meta)
    train=meta[meta["split"].astype(str)=="train"].copy()
    out.mkdir(parents=True,exist_ok=True)
    held_all=set(); rows=[]; foldmap=[]
    for i in range(4):
        jobs=pd.read_csv(protocol_dir/f"fold{i}.csv")
        held=set(jobs.src_spk.astype(str)); assert len(held)==6 and not (held&held_all)
        held_all |= held
        foldmap.extend((spk,i) for spk in sorted(held))
        m=train[~train.speaker.astype(str).isin(held)].copy()
        assert m.speaker.nunique()==18 and not (set(m.speaker.astype(str))&held)
        assert (jobs.src_acc!=jobs.tgt_acc).all()
        d=out/f"fold{i}";d.mkdir(exist_ok=True)
        m.to_csv(d/"metadata_train.csv",index=False)
        jobs.to_csv(d/"jobs_eval.csv",index=False)
        jobs.drop_duplicates("utt_id").to_csv(d/"jobs_unique_source.csv",index=False)
        rows.append((i,len(jobs),jobs.utt_id.nunique(),len(held),m.speaker.nunique()))
    assert len(held_all)==24 and sum(x[1] for x in rows)==5000
    pd.DataFrame(rows,columns=["fold","pairs","source_utts","heldout_speakers","train_speakers"]).to_csv(out/"fold_summary.csv",index=False)
    pd.DataFrame(foldmap,columns=["speaker","fold"]).to_csv(out/"fold_map.csv",index=False)
    print(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("--metadata",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--protocol-dir",type=Path,default=Path(__file__).resolve().parents[1]/"protocols/crossfit")
    a=p.parse_args();prepare(a.metadata,a.protocol_dir,a.out)
if __name__=="__main__":main()
