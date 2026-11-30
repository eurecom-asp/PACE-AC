#!/usr/bin/env python3
"""
Independent speaker-disjoint audio-only accent evaluator.
Frozen OpenAI Whisper-small utterance mean embedding + balanced logistic regression.

This is intentionally reported as an independent cross-fitted Whisper-Utt evaluator,
not as the full phoneme-conditioned PAIR model.
"""
from __future__ import annotations
import argparse, json, math, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, torchaudio, whisper
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

ACCENTS=["Arabic","Mandarin","Hindi","Korean","Spanish","Vietnamese"]
TO_ID={a:i for i,a in enumerate(ACCENTS)}
def canon(x):
    s=str(x).strip().lower().replace("_"," ").replace("-"," ")
    return {
        "arabic":"Arabic","ar":"Arabic",
        "chinese":"Mandarin","mandarin":"Mandarin","mandarin chinese":"Mandarin","zh":"Mandarin",
        "hindi":"Hindi","hi":"Hindi","korean":"Korean","ko":"Korean",
        "spanish":"Spanish","es":"Spanish","vietnamese":"Vietnamese","vi":"Vietnamese",
    }.get(s,str(x).strip())

class Extractor:
    def __init__(self,name,device,cache_dir):
        self.device=device
        self.model=whisper.load_model(name,device=device)
        self.cache=Path(cache_dir); self.cache.mkdir(parents=True,exist_ok=True)
    def key(self,p): return hashlib.sha1(str(Path(p).resolve()).encode()).hexdigest()
    @torch.no_grad()
    def __call__(self,p):
        cp=self.cache/f"{self.key(p)}.npy"
        if cp.exists(): return np.load(cp)
        wav, sr = torchaudio.load(str(p))
        wav = wav.mean(0)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        audio = wav.cpu().numpy().astype(np.float32)

        nsamp=len(audio)
        padded=whisper.pad_or_trim(audio)
        mel=whisper.log_mel_spectrogram(padded,n_mels=self.model.dims.n_mels).to(self.device)
        h=self.model.encoder(mel.unsqueeze(0))[0]
        valid=max(1,min(h.shape[0],int(math.ceil(nsamp/320))))
        e=h[:valid].float().mean(0).cpu().numpy().astype(np.float32)
        np.save(cp,e)
        return e

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--real-manifest",required=True)
    ap.add_argument("--converted-manifest",required=True)
    ap.add_argument("--fold-map",required=True)
    ap.add_argument("--cache-dir",required=True)
    ap.add_argument("--out-dir",required=True)
    ap.add_argument("--model",default="small")
    a=ap.parse_args()

    real=pd.read_csv(a.real_manifest).copy()
    conv=pd.read_csv(a.converted_manifest).copy()
    fm=pd.read_csv(a.fold_map)
    if not {"speaker_id","fold"} <= set(fm.columns): raise KeyError("fold-map needs speaker_id,fold")
    fmap=dict(zip(fm.speaker_id.astype(str),fm.fold.astype(int)))
    nfold=max(fmap.values())+1

    real["_spk"]=real.speaker_id.astype(str)
    real["_acc"]=real.accent.map(canon)
    conv["_spk"]=conv.source_speaker.astype(str)
    conv["_srcacc"]=conv.source_accent.map(canon)
    conv["_tgtacc"]=conv.target_accent.map(canon)

    bad=sorted((set(real["_acc"])|set(conv["_srcacc"])|set(conv["_tgtacc"]))-set(ACCENTS))
    if bad: raise RuntimeError(f"Unknown accent labels: {bad}")
    miss=sorted(set(conv["_spk"])-set(fmap))
    if miss: raise RuntimeError(f"Missing fold assignment: {miss}")

    dev="cuda" if torch.cuda.is_available() else "cpu"
    ext=Extractor(a.model,dev,a.cache_dir)
    print("[1/3] real embeddings",flush=True)
    Xreal=np.stack([ext(p) for p in real.wav_path])
    yreal=np.array([TO_ID[x] for x in real["_acc"]],dtype=int)

    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    fold_models={}; real_preds=[]
    for f in range(nfold):
        held={s for s,k in fmap.items() if k==f}
        tr=(~real["_spk"].isin(held)).to_numpy()
        te=(real["_spk"].isin(held)).to_numpy()
        sc=StandardScaler().fit(Xreal[tr])
        clf=LogisticRegression(max_iter=2000,class_weight="balanced",solver="lbfgs").fit(sc.transform(Xreal[tr]),yreal[tr])
        pr=clf.predict_proba(sc.transform(Xreal[te]))
        yh=pr.argmax(1); idx=np.flatnonzero(te)
        for j,ri in enumerate(idx):
            real_preds.append({
                "fold":f,"speaker":real.iloc[ri]["_spk"],"true_accent":real.iloc[ri]["_acc"],
                "pred_accent":ACCENTS[int(yh[j])],"correct":int(yh[j]==yreal[ri])
            })
        fold_models[f]=(sc,clf)

    rp=pd.DataFrame(real_preds)
    rs={"n":int(len(rp)),"accuracy":float(rp.correct.mean()),
        "macro_f1":float(f1_score(rp.true_accent,rp.pred_accent,labels=ACCENTS,average="macro",zero_division=0))}
    rp.to_csv(out/"real_heldout_predictions.csv",index=False)
    (out/"real_heldout_summary.json").write_text(json.dumps(rs,indent=2))
    print("[REAL]",rs,flush=True)

    print("[2/3] converted/original/noedit embeddings",flush=True)
    rows=[]
    for i,r in conv.iterrows():
        f=fmap[r["_spk"]]; sc,clf=fold_models[f]
        p=clf.predict_proba(sc.transform(ext(r.wav_path)[None,:]))[0]
        pred=int(p.argmax())
        rec=r.to_dict()
        rec.update({
            "fold_eval":f,"pred_accent":ACCENTS[pred],
            "source_hit":int(ACCENTS[pred]==r["_srcacc"]),
            "target_hit":int(ACCENTS[pred]==r["_tgtacc"]),
            "source_prob":float(p[TO_ID[r["_srcacc"]]]),
            "target_prob":float(p[TO_ID[r["_tgtacc"]]]),
        })
        rows.append(rec)
        if (i+1)%100==0: print(f"[{i+1}/{len(conv)}]",flush=True)
    z=pd.DataFrame(rows); z.to_csv(out/"predictions.csv",index=False)
    s=z.groupby("condition").agg(
        n=("pair_id","size"),target_hit=("target_hit","mean"),target_prob=("target_prob","mean"),
        source_hit=("source_hit","mean"),source_prob=("source_prob","mean")
    ).reset_index()
    s.to_csv(out/"summary.csv",index=False)
    print("[3/3]")
    print(s.to_string(index=False))

if __name__=="__main__":
    main()
