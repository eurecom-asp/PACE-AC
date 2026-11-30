#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--crossfit-dir", required=True, type=Path)
CF = parser.parse_args().crossfit_dir

EV=CF/"auto_eval_v2"
EV.mkdir(parents=True, exist_ok=True)

expected={
    0:1230,
    1:1250,
    2:1250,
    3:1270,
}

parts=[]

for f,n in expected.items():

    p=(
        CF
        / f"fold{f}"
        / "retrieval_provenance_trace"
        / "retrieval_provenance.csv"
    )

    if not p.exists():
        raise FileNotFoundError(p)

    d=pd.read_csv(p)

    if len(d) != n:
        raise RuntimeError(
            f"fold{f}: {len(d)} != {n}"
        )

    d["fold"]=f

    parts.append(d)

df=pd.concat(
    parts,
    ignore_index=True,
)

if len(df) != 5000:
    raise RuntimeError(
        f"Expected 5000 traces, got {len(df)}"
    )

raw=EV/"retrieval_provenance_all5000.csv"
df.to_csv(
    raw,
    index=False,
)


metrics=[
    "hard_available_speakers",
    "hard_unique_retrieved_speakers",
    "hard_dominant_speaker_share",
    "hard_top2_speaker_share",
    "hard_normalized_speaker_entropy",
    "hard_speaker_hhi",
    "hard_top1_dominant_speaker_share",
    "hard_mean_unique_speakers_per_frame",
]


def summarize(g, label):

    row={
        "group":label,
        "n_pairs":len(g),
    }

    for m in metrics:

        row[f"mean_{m}"]=float(
            g[m].mean()
        )

        if "share" in m:
            row[f"p95_{m}"]=float(
                g[m].quantile(.95)
            )

    row[
        "fraction_dominant_share_gt_0p50"
    ]=float(
        (
            g[
                "hard_dominant_speaker_share"
            ] > .50
        ).mean()
    )

    row[
        "fraction_dominant_share_gt_0p75"
    ]=float(
        (
            g[
                "hard_dominant_speaker_share"
            ] > .75
        ).mean()
    )

    # Across conversions: does one target speaker
    # become the dominant retrieval speaker unusually often?
    vc=(
        g[
            "hard_dominant_speaker"
        ]
        .value_counts(
            normalize=True
        )
    )

    row[
        "max_fraction_pairs_same_dominant_speaker"
    ]=float(
        vc.iloc[0]
        if len(vc)
        else np.nan
    )

    row[
        "most_common_dominant_speaker"
    ]=(
        str(vc.index[0])
        if len(vc)
        else ""
    )

    return row


rows=[
    summarize(
        df,
        "ALL",
    )
]

for acc,g in df.groupby(
    "tgt_acc"
):

    rows.append(
        summarize(
            g,
            str(acc),
        )
    )

summary=pd.DataFrame(rows)

summary_path=(
    EV
    / "retrieval_provenance_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False,
)


# ============================================================
# Additional target-accent × target-bank-speaker table
# ============================================================

dominant=(
    df.groupby(
        [
            "tgt_acc",
            "hard_dominant_speaker",
        ]
    )
    .size()
    .rename("n_pairs")
    .reset_index()
)

dominant[
    "fraction_within_target_accent"
]=(
    dominant[
        "n_pairs"
    ]
    /
    dominant.groupby(
        "tgt_acc"
    )[
        "n_pairs"
    ].transform(
        "sum"
    )
)

dominant_path=(
    EV
    / "retrieval_dominant_speaker_by_accent.csv"
)

dominant.to_csv(
    dominant_path,
    index=False,
)


print(
    "============================================================"
)
print(
    "RETRIEVAL PROVENANCE SUMMARY"
)
print(
    "============================================================"
)

print(
    summary.to_string(
        index=False
    )
)

print()
print(
    "============================================================"
)
print(
    "DOMINANT SPEAKER BY TARGET ACCENT"
)
print(
    "============================================================"
)

print(
    dominant.to_string(
        index=False
    )
)

print()
print("PASS")
print(raw)
print(summary_path)
print(dominant_path)
