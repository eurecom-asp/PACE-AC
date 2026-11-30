#!/usr/bin/env python3
from __future__ import annotations
import argparse, string
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torchaudio
import whisper
from jiwer import wer, cer
from pystoi import stoi
from resemblyzer import VoiceEncoder, preprocess_wav

def norm_text(s):
    s=str(s).lower()
    s=s.translate(str.maketrans("","",string.punctuation))
    return " ".join(s.split())

def load_mono(path,sr=16000):
    w,r=torchaudio.load(str(path))
    w=w.mean(0)
    if r!=sr: w=torchaudio.functional.resample(w,r,sr)
    return w.numpy().astype(np.float32)

def asr(model,path):
    # Read WAV directly with torchaudio so compute nodes do not require ffmpeg.
    wav, sr = torchaudio.load(str(path))
    wav = wav.mean(0)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    audio = wav.cpu().numpy().astype(np.float32)

    out = model.transcribe(
        audio,
        fp16=torch.cuda.is_available()
    )
    return norm_text(out["text"])

def unit(x):
    x=np.asarray(x,dtype=np.float32)
    return x/(np.linalg.norm(x)+1e-12)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",required=True)
    ap.add_argument("--whisper-model",default="base")
    ap.add_argument("--out",required=True)
    a=ap.parse_args()

    df=pd.read_csv(a.manifest)
    for c in ("condition","wav_path","source_wav","text","source_speaker","source_accent","target_accent"):
        if c not in df: raise KeyError(c)

    dev="cuda" if torch.cuda.is_available() else "cpu"
    wm=whisper.load_model(a.whisper_model,device=dev)
    ve=VoiceEncoder(device=dev)

    asr_cache={}
    emb_cache={}
    src_audio_cache={}

    def get_asr(p):
        p=str(p)
        if p not in asr_cache: asr_cache[p]=asr(wm,p)
        return asr_cache[p]

    def get_emb(p):
        p=str(p)
        if p not in emb_cache:
            emb_cache[p]=unit(ve.embed_utterance(preprocess_wav(Path(p))))
        return emb_cache[p]

    rows=[]
    for i,row in df.iterrows():
        wav=str(row.wav_path); src=str(row.source_wav); gt=norm_text(row.text)
        hyp=get_asr(wav); src_hyp=get_asr(src)
        rec=row.to_dict()
        rec.update({
            "asr_text":hyp,
            "source_asr_text":src_hyp,
            "gt_wer":wer(gt,hyp),
            "gt_cer":cer(gt,hyp),
            "source_gt_wer":wer(gt,src_hyp),
            "source_gt_cer":cer(gt,src_hyp),
            "source_vs_output_wer":wer(src_hyp,hyp),
            "source_vs_output_cer":cer(src_hyp,hyp),
        })
        if Path(wav).resolve()==Path(src).resolve():
            rec["stoi_source_output"]=1.0
            rec["secs_source_output"]=1.0
        else:
            if src not in src_audio_cache:
                src_audio_cache[src]=load_mono(src)
            x=src_audio_cache[src]
            y=load_mono(wav)
            n=min(len(x),len(y))
            rec["stoi_source_output"]=float(stoi(x[:n],y[:n],16000,extended=False))
            rec["secs_source_output"]=float(np.dot(get_emb(src),get_emb(wav)))
        rows.append(rec)
        if (i+1)%50==0: print(f"[{i+1}/{len(df)}]",flush=True)

    z=pd.DataFrame(rows)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    z.to_csv(out,index=False)
    metrics=["gt_wer","gt_cer","source_gt_wer","source_gt_cer",
             "source_vs_output_wer","source_vs_output_cer",
             "stoi_source_output","secs_source_output"]
    s=z.groupby("condition")[metrics].mean(numeric_only=True).reset_index()
    s.to_csv(out.with_name("objective_summary.csv"),index=False)
    print(s.to_string(index=False))

if __name__=="__main__":
    main()
