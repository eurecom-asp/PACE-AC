#!/usr/bin/env python3
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

import argparse
parser = argparse.ArgumentParser(description="Prepare evaluation manifests for the archived four-fold protocol")
parser.add_argument("--crossfit-dir", type=Path, required=True)
parser.add_argument("--metadata", type=Path, required=True)
parser.add_argument("--wav-root", type=Path, required=True)
parser.add_argument("--transcripts-dir", type=Path, required=True, help="Contains fold0..fold3/train.jsonl and test.jsonl, with transcript and speaker/audio IDs")
parser.add_argument("--jobs", type=Path, default=Path(__file__).resolve().parents[2] / "protocols/jobs_full.csv")
a = parser.parse_args()
CF = a.crossfit_dir
JOBS = a.jobs
PACE = CF / "pace_full_pairs.csv"
NOEDIT = CF / "noedit_resynthesis_pairs.csv"
META = a.metadata
FOLD_MAP = CF / "fold_map.csv"
PAIR_FOLDS = a.transcripts_dir
OUT = CF / "auto_eval_v2"

WAV_CANDS = [
    "out_wav","output_wav","wav_out","converted_wav","gen_wav",
    "dst_wav","out_path","output_path","wav_path","wav","cv_wav"
]
TEXT_CANDS = ["text","transcript","sentence","normalized_text","source_text"]
WAV_JSON_CANDS = ["wav_path","audio_path","path","wav","source_wav","src_wav"]
UID_CANDS = ["utt_id","id","utterance_id","uid"]

def detect_output_wav(df, src_col="src_wav"):
    for c in WAV_CANDS:
        if c in df.columns and c != src_col:
            vals=df[c].dropna().astype(str)
            if len(vals) and vals.str.lower().str.endswith((".wav",".flac",".mp3",".m4a",".ogg")).mean() > .5:
                return c
    # fallback: any path-like audio column other than source
    for c in df.columns:
        if c == src_col: continue
        vals=df[c].dropna().astype(str)
        if len(vals) and vals.str.lower().str.endswith((".wav",".flac")).mean() > .8:
            return c
    raise RuntimeError("Cannot detect generated-audio column. Columns="+repr(list(df.columns)))

def read_jsonl(path):
    rows=[]
    with open(path,encoding="utf-8") as f:
        for ln in f:
            ln=ln.strip()
            if ln: rows.append(json.loads(ln))
    return rows

def first(d, keys):
    for k in keys:
        if k in d and d[k] not in (None,""):
            return d[k]
    return None

def _speaker_from_json_row(r, wav):
    # Prefer the explicit speaker field.
    spk = (
        r.get("speaker")
        or r.get("speaker_id")
        or r.get("spk")
    )
    if spk not in (None, ""):
        return str(spk)

    # Fallback for paths such as .../HKK/wav/arctic_a0001.wav
    if wav:
        q = Path(str(wav))
        if q.parent.name.lower() in {"wav", "wav16", "wavs"}:
            return q.parent.parent.name
        return q.parent.name

    return ""


def build_text_index():
    # L2-ARCTIC basename such as arctic_a0078 is NOT globally unique.
    # The primary key is therefore speaker + basename.
    #
    # utt_id is retained only when it maps unambiguously to one transcript.
    by_spkstem = {}
    uid_to_texts = {}
    n = 0

    for fold in range(4):
        for split in ("train", "test"):
            p = PAIR_FOLDS / f"fold{fold}" / f"{split}.jsonl"
            if not p.exists():
                continue

            for r in read_jsonl(p):
                txt = first(r, TEXT_CANDS)
                wav = first(r, WAV_JSON_CANDS)
                uid = first(r, UID_CANDS)

                if txt is None:
                    continue

                txt = str(txt).strip()
                if not txt:
                    continue

                stem = Path(str(wav)).stem if wav else ""
                spk = _speaker_from_json_row(r, wav)

                # Primary safe index: speaker + utterance basename.
                if spk and stem:
                    key = f"{spk}_{stem}"
                    old = by_spkstem.get(key)

                    if old is not None and old != txt:
                        raise RuntimeError(
                            f"Transcript conflict for speaker+stem: {key}"
                        )

                    by_spkstem[key] = txt

                # utt_id can be ambiguous across speakers/datasets.
                # Keep it only if all occurrences agree.
                if uid not in (None, ""):
                    uid_to_texts.setdefault(str(uid), set()).add(txt)

                n += 1

    if n == 0:
        raise RuntimeError(
            f"No transcript-bearing JSONL found below {PAIR_FOLDS}"
        )

    by_uid = {
        uid: next(iter(texts))
        for uid, texts in uid_to_texts.items()
        if len(texts) == 1
    }

    print(
        f"Transcript index: rows={n}, "
        f"speaker+stem={len(by_spkstem)}, "
        f"unambiguous_uid={len(by_uid)}"
    )

    return by_uid, by_spkstem


def add_text(df, idx):
    by_uid, by_spkstem = idx

    out = []
    miss = []

    for r in df.itertuples(index=False):
        d = r._asdict()

        uid = str(d["utt_id"])
        spk = str(d["src_spk"])
        stem = Path(str(d["src_wav"])).stem

        # speaker+stem is the preferred L2-ARCTIC-safe lookup.
        t = by_spkstem.get(f"{spk}_{stem}")

        # Only use utt_id when that ID was proven unambiguous.
        if not t:
            t = by_uid.get(uid)

        if not t:
            miss.append((uid, spk, stem))
            out.append("")
        else:
            out.append(t)

    if miss:
        raise RuntimeError(
            "Missing GT transcripts, first 10=" + repr(miss[:10])
        )

    z = df.copy()
    z["text"] = out
    return z


def resolve_meta_path(s):
    p=Path(str(s))
    if p.exists(): return str(p)
    roots=[a.wav_root]
    for r in roots:
        q=r/p
        if q.exists(): return str(q)
    return str(p)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for p in (JOBS,PACE,NOEDIT,META,FOLD_MAP):
        if not p.exists(): raise FileNotFoundError(p)

    jobs=pd.read_csv(JOBS)
    jobs["src_wav"] = jobs["src_wav"].map(resolve_meta_path)
    pace=pd.read_csv(PACE)
    noedit=pd.read_csv(NOEDIT)
    meta=pd.read_csv(META)
    fmap=pd.read_csv(FOLD_MAP)

    assert len(jobs)==5000, len(jobs)
    assert len(pace)==5000, len(pace)
    assert len(noedit)==jobs["utt_id"].nunique(), (len(noedit),jobs["utt_id"].nunique())

    pace_wav=detect_output_wav(pace)
    noedit_wav=detect_output_wav(noedit)
    print("PACE_WAV_COL =",pace_wav)
    print("NOEDIT_WAV_COL =",noedit_wav)

    # Enforce protocol metadata from the frozen jobs file.
    keys=["utt_id","src_spk","src_acc","tgt_acc","src_wav"]
    for c in keys:
        if c not in pace.columns:
            if c=="tgt_acc":
                pace=pace.merge(jobs[["utt_id","tgt_acc"]],on="utt_id",how="left")
            else:
                pace=pace.merge(jobs[["utt_id",c]].drop_duplicates(),on="utt_id",how="left")
    # Exact pair merge guard.
    jkey=jobs[["utt_id","tgt_acc","src_spk","src_acc","src_wav"]].copy()
    if not {"utt_id","tgt_acc"} <= set(pace.columns):
        raise RuntimeError("PACE pairs lack utt_id/tgt_acc")
    psmall=pace[["utt_id","tgt_acc",pace_wav]].copy()
    psmall=psmall.rename(columns={pace_wav:"wav_path"})
    pace_eval=jkey.merge(psmall,on=["utt_id","tgt_acc"],how="left",validate="one_to_one")
    if pace_eval.wav_path.isna().any():
        raise RuntimeError("PACE pair merge left missing outputs")

    # no-edit is one waveform per source utterance.
    if "utt_id" not in noedit.columns:
        raise RuntimeError("No-edit CSV lacks utt_id")
    nsmall=noedit[["utt_id",noedit_wav]].drop_duplicates("utt_id").rename(columns={noedit_wav:"wav_path"})
    sources=jobs[["utt_id","src_spk","src_acc","src_wav"]].drop_duplicates("utt_id")
    noedit_native=sources.merge(nsmall,on="utt_id",how="left",validate="one_to_one")
    if noedit_native.wav_path.isna().any():
        raise RuntimeError("No-edit merge left missing outputs")

    idx=build_text_index()
    pace_eval=add_text(pace_eval,idx)
    noedit_native=add_text(noedit_native,idx)
    original_native=noedit_native[["utt_id","src_spk","src_acc","src_wav","text"]].copy()
    original_native["wav_path"]=original_native["src_wav"]

    # Speaker fold.
    if "speaker" in fmap.columns:
        fmap=fmap.rename(columns={"speaker":"src_spk"})
    elif "speaker_id" in fmap.columns:
        fmap=fmap.rename(columns={"speaker_id":"src_spk"})
    if not {"src_spk","fold"} <= set(fmap.columns):
        raise RuntimeError("fold_map.csv needs speaker/src_spk and fold")
    fm=fmap[["src_spk","fold"]].drop_duplicates()
    for z in (pace_eval,noedit_native,original_native):
        z["src_spk"]=z["src_spk"].astype(str)

    def enrich(z):
        return z.merge(fm,on="src_spk",how="left",validate="many_to_one")

    pace_eval=enrich(pace_eval)
    noedit_native=enrich(noedit_native)
    original_native=enrich(original_native)

    pace_eval["condition"]="pace_crossfit"
    pace_eval["target_acc"]=pace_eval["tgt_acc"]
    pace_eval["pair_id"]=pace_eval["utt_id"].astype(str)+"__to_"+pace_eval["tgt_acc"].astype(str)

    noedit_native["condition"]="noedit_native"
    noedit_native["target_acc"]=noedit_native["src_acc"]
    noedit_native["pair_id"]="noedit__"+noedit_native["utt_id"].astype(str)

    original_native["condition"]="original_native"
    original_native["target_acc"]=original_native["src_acc"]
    original_native["pair_id"]="original__"+original_native["utt_id"].astype(str)

    objective=pd.concat([original_native,noedit_native,pace_eval],ignore_index=True,sort=False)
    objective=objective.rename(columns={"src_spk":"source_speaker","src_acc":"source_accent","target_acc":"target_accent","src_wav":"source_wav"})
    objective.to_csv(OUT/"objective_conditions.csv",index=False)

    # Target-expanded original/no-edit for a fair automatic target-hit baseline.
    base=add_text(jobs.copy(),idx)
    base=base.merge(fm,on="src_spk",how="left",validate="many_to_one")
    orig_t=base[["utt_id","src_spk","src_acc","tgt_acc","src_wav","text","fold"]].copy()
    orig_t["wav_path"]=orig_t["src_wav"]
    orig_t["condition"]="original_targetexpanded"
    orig_t["pair_id"]="origT__"+orig_t["utt_id"].astype(str)+"__to_"+orig_t["tgt_acc"].astype(str)

    no_t=base[["utt_id","src_spk","src_acc","tgt_acc","src_wav","text","fold"]].merge(nsmall,on="utt_id",how="left",validate="many_to_one")
    no_t["condition"]="noedit_targetexpanded"
    no_t["pair_id"]="noeditT__"+no_t["utt_id"].astype(str)+"__to_"+no_t["tgt_acc"].astype(str)

    pace_a=pace_eval.rename(columns={
        "source_speaker":"src_spk","source_accent":"src_acc",
        "target_accent":"tgt_acc","source_wav":"src_wav"
    })
    accent=pd.concat([orig_t,no_t,pace_a],ignore_index=True,sort=False)
    accent=accent.rename(columns={"src_spk":"source_speaker","src_acc":"source_accent","tgt_acc":"target_accent","src_wav":"source_wav"})
    accent.to_csv(OUT/"accent_conditions.csv",index=False)

    # Real speech manifest for the independent speaker-disjoint evaluator.
    need={"speaker","accent","path","utt_id"}
    if not need <= set(meta.columns):
        raise RuntimeError(f"metadata_l2arctic.csv missing {need-set(meta.columns)}")
    real=meta[meta["split"].astype(str).eq("train")][["utt_id","speaker","accent","path"]].copy()
    real=real.rename(columns={"speaker":"speaker_id","path":"wav_path"})
    real["wav_path"]=real["wav_path"].map(resolve_meta_path)
    real=real[real["speaker_id"].astype(str).isin(set(fm["src_spk"].astype(str)))]
    missing=[p for p in real["wav_path"].astype(str).drop_duplicates() if not Path(p).exists()]
    if missing:
        raise RuntimeError("Real-manifest audio missing, first 10="+repr(missing[:10]))
    real.to_csv(OUT/"real_speech_24spk.csv",index=False)

    ff=fmap.rename(columns={"src_spk":"speaker_id"})[["speaker_id","fold"]].drop_duplicates()
    ff.to_csv(OUT/"fold_map_standard.csv",index=False)

    # Quick audio existence.
    for name,z in [("objective",objective),("accent",accent)]:
        bad=[p for p in z["wav_path"].astype(str).drop_duplicates() if not Path(p).exists()]
        if bad: raise RuntimeError(f"{name} missing audio first 10={bad[:10]}")

    print("PASS")
    print("OUT =",OUT)
    print("objective rows =",len(objective), objective.groupby("condition").size().to_dict())
    print("accent rows    =",len(accent), accent.groupby("condition").size().to_dict())
    print("real rows      =",len(real),"speakers=",real.speaker_id.nunique())
    print("fold map       =",ff.sort_values(["fold","speaker_id"]).to_dict("records"))

if __name__=="__main__":
    main()
