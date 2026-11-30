#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--eval-dir", required=True, type=Path)
ROOT = parser.parse_args().eval_dir

REPS = 10000
SEED = 20260814


def run_bootstrap(
    df,
    cond_a,
    cond_b,
    metric,
    cluster="source_speaker",
    reps=REPS,
    seed=SEED,
):
    """
    Estimate A-B using source-speaker clustered bootstrap.

    Important:
    the same sampled speaker list is used for both conditions,
    preserving the paired cluster structure.
    """

    z = df[df["condition"].isin([cond_a, cond_b])].copy()

    if metric not in z.columns:
        raise KeyError(metric)

    z[cluster] = z[cluster].astype(str)

    speakers = sorted(z[cluster].unique())

    by_spk = {
        s: z[z[cluster] == s].copy()
        for s in speakers
    }

    observed = (
        z.loc[z.condition == cond_a, metric].mean()
        -
        z.loc[z.condition == cond_b, metric].mean()
    )

    rng = np.random.default_rng(seed)

    vals = []

    for _ in range(reps):
        draw = rng.choice(
            speakers,
            size=len(speakers),
            replace=True,
        )

        boot = pd.concat(
            [by_spk[s] for s in draw],
            ignore_index=True,
        )

        va = boot.loc[
            boot.condition == cond_a,
            metric
        ].mean()

        vb = boot.loc[
            boot.condition == cond_b,
            metric
        ].mean()

        vals.append(float(va - vb))

    vals = np.asarray(vals)

    lo, hi = np.quantile(vals, [0.025, 0.975])

    return {
        "comparison": f"{cond_a} - {cond_b}",
        "metric": metric,
        "difference": float(observed),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "excludes_zero": bool((lo > 0) or (hi < 0)),
        "n_speakers": int(len(speakers)),
        "bootstrap_reps": int(reps),
    }


rows = []

# ------------------------------------------------------------
# A. Objective metrics
# ------------------------------------------------------------

obj = pd.read_csv(ROOT / "objective_scores.csv")

objective_metrics = [
    "gt_wer",
    "gt_cer",
    "source_vs_output_wer",
    "source_vs_output_cer",
    "stoi_source_output",
    "secs_source_output",
]

for m in objective_metrics:

    # editing beyond resynthesis
    rows.append(
        run_bootstrap(
            obj,
            "pace_crossfit",
            "noedit_native",
            m,
        )
    )

    # reconstruction effect
    rows.append(
        run_bootstrap(
            obj,
            "noedit_native",
            "original_native",
            m,
        )
    )


# ------------------------------------------------------------
# B. Existing HF accent classifier
# ------------------------------------------------------------

hf = pd.read_csv(
    ROOT / "hf_current_classifier/predictions.csv"
)

accent_metrics = [
    "target_hit",
    "target_prob",
    "source_hit",
    "source_prob",
]

for m in accent_metrics:

    rows.append(
        run_bootstrap(
            hf,
            "pace_crossfit",
            "noedit_targetexpanded",
            m,
        )
    )

    rows.append(
        run_bootstrap(
            hf,
            "noedit_targetexpanded",
            "original_targetexpanded",
            m,
        )
    )


# ------------------------------------------------------------
# C. Independent speaker-disjoint evaluator
# ------------------------------------------------------------

ind = pd.read_csv(
    ROOT / "independent_whisper_utt/predictions.csv"
)

for m in accent_metrics:

    rows.append(
        run_bootstrap(
            ind,
            "pace_crossfit",
            "noedit_targetexpanded",
            m,
        )
    )

    rows.append(
        run_bootstrap(
            ind,
            "noedit_targetexpanded",
            "original_targetexpanded",
            m,
        )
    )


out = pd.DataFrame(rows)

out_file = ROOT / "paired_cluster_bootstrap.csv"
out.to_csv(out_file, index=False)

print(out.to_string(index=False))

print()
print("[PASS] paired speaker-cluster bootstrap")
print(out_file)
