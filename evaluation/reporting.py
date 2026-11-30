"""Join conversion receipts and metric records on the full pair key."""

import csv
import json
import statistics
from pathlib import Path

METRICS = (
    "WER",
    "CER",
    "STOI",
    "ECAPA_SIM",
    "Resemblyzer_SIM",
    "AccentAccuracy",
    "TargetProb",
)


CONFIG_FIELDS = (
    "profile",
    "uot_solver",
    "experiment",
    "alpha_n",
    "hard_blend_gamma",
    "topk",
    "retrieval_space",
    "downsample",
    "match_stride",
    "reg",
    "reg_m",
)


def write(path, rows):
    if not rows:
        raise ValueError(f"No records for {path.name}")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    scored = [r for r in rows if "WER" in r]
    config = {}
    for field in CONFIG_FIELDS:
        values = {r[field] for r in rows if r.get(field) not in (None, "")}
        if len(values) > 1:
            raise ValueError(f"Mixed {field} values within a named variant")
        config[field] = next(iter(values), "")
    return dict(
        **config,
        n_total=len(rows),
        n_generated=sum(r["generation_success"] for r in rows),
        n_failed=sum(not r["generation_success"] for r in rows),
        n_scored=len(scored),
        n_uot_converged=sum(r.get("uot_converged") is True for r in rows),
        n_uot_nonconverged=sum(
            r.get("uot_status") == "UOT_NOT_CONVERGED" for r in rows
        ),
        n_uot_numerical_failure=sum(
            r.get("uot_status") == "UOT_NUMERICAL_FAILURE" for r in rows
        ),
        runtime_pair_sum_s=sum(float(r.get("runtime_s") or 0) for r in rows),
        evaluation_pair_sum_s=sum(r["evaluation_s"] for r in scored),
        accent_hits=sum(int(r["AccentAccuracy"]) for r in scored),
        **{
            k: statistics.mean(r[k] for r in scored) if scored else None
            for k in METRICS
        },
    )


def render(records, metrics, out, configs=None):
    def key(r):
        return r["variant"], r["utt_id"], r["tgt_acc"]

    scores = {key(r): r for r in metrics}
    if len(scores) != len(metrics) or len({key(r) for r in records}) != len(records):
        raise ValueError("Duplicate pair key")
    expected = {key(r) for r in records if r["generation_success"]}
    if expected != scores.keys():
        raise ValueError(
            f"Mismatch between successful conversions and scored pairs: {len(expected)} vs {len(scores)}"
        )
    rows = []
    for r in records:
        config = (configs or {}).get(r["variant"], {})
        fields = {k: config[k] for k in CONFIG_FIELDS if k in config}
        if (
            fields.get("uot_solver")
            and r.get("uot_solver")
            and fields["uot_solver"] != r["uot_solver"]
        ):
            raise ValueError(
                "Solver mismatch between run metadata and pair diagnostics"
            )
        rows.append({**fields, **r, **scores.get(key(r), {})})
    write(out / "per_utterance_metrics.csv", rows)
    overall = []
    accents = []
    for arm in sorted({r["variant"] for r in rows}):
        subset = [r for r in rows if r["variant"] == arm]
        overall.append(dict(variant=arm, **summarize(subset)))
        for accent in sorted({r["tgt_acc"] for r in subset}):
            accents.append(
                dict(
                    variant=arm,
                    tgt_acc=accent,
                    **summarize([r for r in subset if r["tgt_acc"] == accent]),
                )
            )
    write(out / "overall_summary.csv", overall)
    write(out / "per_accent_summary.csv", accents)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]
