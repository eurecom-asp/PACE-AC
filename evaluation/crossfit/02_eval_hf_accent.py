#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torchaudio
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

ACCENTS=["Arabic","Mandarin","Hindi","Korean","Spanish","Vietnamese"]
def canon(x):
    s=str(x).strip().lower().replace("_"," ").replace("-"," ")
    return {
        "arabic":"Arabic","ar":"Arabic",
        "chinese":"Mandarin","mandarin":"Mandarin","mandarin chinese":"Mandarin","zh":"Mandarin",
        "hindi":"Hindi","hi":"Hindi","korean":"Korean","ko":"Korean",
        "spanish":"Spanish","es":"Spanish","vietnamese":"Vietnamese","vi":"Vietnamese",
    }.get(s,str(x).strip())

def load_audio(path,sr=16000):
    wav,rate=torchaudio.load(str(path))
    wav=wav.mean(0)
    if rate!=sr: wav=torchaudio.functional.resample(wav,rate,sr)
    return wav.numpy()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",required=True)
    ap.add_argument("--model",default="kaysrubio/accent-id-distilhubert-finetuned-l2-arctic2")
    ap.add_argument("--revision", default="0f2278352fca960771fd476bec4a6e61a28cda3c")
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--out-dir",required=True)
    a=ap.parse_args()
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.manifest)
    for c in ("wav_path","condition","source_accent","target_accent"):
        if c not in df: raise KeyError(c)

    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fe=AutoFeatureExtractor.from_pretrained(a.model, revision=a.revision)
    model=AutoModelForAudioClassification.from_pretrained(a.model, revision=a.revision).to(dev).eval()
    id2label={int(k):v for k,v in model.config.id2label.items()}

    # Deduplicate identical audio, then merge predictions back to target-expanded rows.
    uq=df[["wav_path"]].drop_duplicates().reset_index(drop=True)
    pred_by_path={}
    with torch.no_grad():
        for st in range(0,len(uq),a.batch_size):
            paths=uq.iloc[st:st+a.batch_size].wav_path.astype(str).tolist()
            arr=[load_audio(p) for p in paths]
            inp=fe(arr,sampling_rate=16000,padding=True,return_tensors="pt")
            inp={k:v.to(dev) for k,v in inp.items()}
            prob=model(**inp).logits.softmax(-1).cpu().numpy()
            for i,p in enumerate(paths):
                d={}
                j=int(prob[i].argmax())
                d["pred_accent"]=canon(id2label[j])
                d["pred_prob"]=float(prob[i,j])
                for k in range(prob.shape[1]):
                    d[f"prob__{canon(id2label[k])}"]=float(prob[i,k])
                pred_by_path[p]=d
            print(f"[audio {min(st+a.batch_size,len(uq))}/{len(uq)}]",flush=True)

    rows=[]
    for _,r in df.iterrows():
        rec=r.to_dict()
        rec.update(pred_by_path[str(r.wav_path)])
        src=canon(r.source_accent); tgt=canon(r.target_accent)
        rec["source_accent_canonical"]=src
        rec["target_accent_canonical"]=tgt
        rec["source_hit"]=int(rec["pred_accent"]==src)
        rec["target_hit"]=int(rec["pred_accent"]==tgt)
        rec["source_prob"]=rec.get(f"prob__{src}",np.nan)
        rec["target_prob"]=rec.get(f"prob__{tgt}",np.nan)
        rows.append(rec)
    z=pd.DataFrame(rows)
    z.to_csv(out/"predictions.csv",index=False)
    s=z.groupby("condition").agg(
        n=("pair_id","size"),
        target_hit=("target_hit","mean"),
        target_prob=("target_prob","mean"),
        source_hit=("source_hit","mean"),
        source_prob=("source_prob","mean"),
    ).reset_index()
    s.to_csv(out/"summary.csv",index=False)
    print(s.to_string(index=False))

if __name__=="__main__":
    main()
