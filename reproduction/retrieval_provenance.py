#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import argparse
import time
import resource
from pace_ac.runner import iter_jobs, load_bank, maybe_resample_features
from pace_ac.solvers import AlignmentFailure, empty_diagnostics
from pace_ac.cli import add_solver_options
import csv
import json
from typing import Dict, Tuple

import numpy as np
import torch
import torchaudio

from pace_ac.synthesis import build_hifigan, build_wavlm, _save_with_limiter
from pace_ac.retrieval import KNeighborsVC, fast_cosine_dist
from pace_ac.transport import selective_uot_align



def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-root", type=Path, default=None)
    ap.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=[
            "full",
            "no_uot",
            "no_knn",
            "full_space_uot",
        ],
    )
    ap.add_argument("--jobs_csv", type=Path, required=True)
    ap.add_argument("--bank_dir", type=Path, required=True)
    ap.add_argument("--out_root", type=Path, required=True)

    ap.add_argument("--U_nat", type=Path, default=None)

    ap.add_argument("--alpha_n", type=float, default=0.6)
    ap.add_argument("--reg", type=float, default=0.01)
    ap.add_argument("--reg_m", type=float, default=0.1)
    ap.add_argument("--downsample", type=int, default=5)

    ap.add_argument("--match_stride", type=int, default=5)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--hard_blend_gamma", type=float, default=1.0)

    ap.add_argument("--hifigan_ckpt", type=Path, required=True)
    ap.add_argument("--hifigan_cfg", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")

    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--max_jobs", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    add_solver_options(ap)
    ap.add_argument("--save_debug_json", action="store_true")
    return ap.parse_args()


def maybe_uot(Z_np: np.ndarray, Bn: np.ndarray, Pn: np.ndarray | None, args, diagnostics=None, device="cpu") -> np.ndarray:
    if args.experiment == "no_uot":
        return Z_np
    if args.experiment in {"full", "no_knn"}:
        return selective_uot_align(
            Z_np, Bn, Pn,
            reg=args.reg, reg_m=args.reg_m,
            solver=args.uot_solver, diagnostics=diagnostics, device=device,
            downsample=args.downsample, alpha=args.alpha_n
        )
    if args.experiment == "full_space_uot":
        return selective_uot_align(
            Z_np, Bn, None,
            reg=args.reg, reg_m=args.reg_m,
            solver=args.uot_solver, diagnostics=diagnostics, device=device,
            downsample=args.downsample, alpha=args.alpha_n
        )
    raise ValueError(args.experiment)



_PROVENANCE_CACHE = {}


def _load_provenance_speakers(
    bank_dir: Path,
    tgt_acc: str,
    stride: int,
):
    """
    Return speaker IDs aligned exactly with:
        Bn[::stride]
    """

    label = str(tgt_acc).strip().lower()

    key = (
        str(bank_dir.resolve()),
        label,
        int(stride),
    )

    if key in _PROVENANCE_CACHE:
        return _PROVENANCE_CACHE[key]

    p = (
        bank_dir
        / f"bank_nat_{label}.provenance.csv"
    )

    if not p.exists():
        raise FileNotFoundError(
            f"Missing provenance sidecar: {p}"
        )

    with open(
        p,
        "r",
        newline="",
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    speakers = np.asarray(
        [
            str(r["speaker"])
            for r in rows
        ],
        dtype=object,
    )

    speakers = speakers[
        ::max(1, int(stride))
    ]

    _PROVENANCE_CACHE[key] = speakers

    return speakers


@torch.inference_mode()
def hard_retrieve_features(
    query_seq: torch.Tensor,
    matching_set: torch.Tensor,
    *,
    topk: int,
    gamma: float,
    target_duration: float,
    sr: int,
    hop_length: int,
    device: torch.device,
    speaker_ids=None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    query_seq = query_seq.to(device)
    matching_set = matching_set.to(device)
    query_seq = maybe_resample_features(query_seq, target_duration, sr, hop_length)
    dists = fast_cosine_dist(query_seq, matching_set, device=device)
    best = dists.topk(
        k=topk,
        largest=False,
        dim=-1,
    )

    provenance_stats = {}

    if speaker_ids is not None:

        speaker_ids = np.asarray(
            speaker_ids,
            dtype=object,
        )

        if len(speaker_ids) != matching_set.shape[0]:
            raise RuntimeError(
                "Provenance length mismatch: "
                f"{len(speaker_ids)} vs "
                f"{matching_set.shape[0]}"
            )

        idx = (
            best.indices
            .detach()
            .cpu()
            .numpy()
        )

        retrieved = speaker_ids[idx]

        flat = retrieved.reshape(-1)

        names, counts = np.unique(
            flat,
            return_counts=True,
        )

        probs = (
            counts.astype(np.float64)
            / counts.sum()
        )

        order = np.argsort(
            probs
        )[::-1]

        dominant_name = str(
            names[order[0]]
        )

        dominant_share = float(
            probs[order[0]]
        )

        top2_share = float(
            probs[order[:2]].sum()
        )

        entropy = float(
            -np.sum(
                probs
                * np.log(
                    probs + 1e-12
                )
            )
        )

        available = int(
            len(
                np.unique(
                    speaker_ids
                )
            )
        )

        if available > 1:
            norm_entropy = float(
                entropy
                / np.log(available)
            )
        else:
            norm_entropy = 0.0

        hhi = float(
            np.sum(
                probs ** 2
            )
        )

        top1 = retrieved[:, 0]

        n1, c1 = np.unique(
            top1,
            return_counts=True,
        )

        p1 = (
            c1.astype(np.float64)
            / c1.sum()
        )

        o1 = np.argsort(
            p1
        )[::-1]

        top1_dom_name = str(
            n1[o1[0]]
        )

        top1_dom_share = float(
            p1[o1[0]]
        )

        frame_unique = np.asarray(
            [
                len(np.unique(row))
                for row in retrieved
            ],
            dtype=np.float64,
        )

        provenance_stats = {
            "hard_n_query_frames":
                int(idx.shape[0]),

            "hard_n_assignments":
                int(idx.size),

            "hard_available_speakers":
                available,

            "hard_unique_retrieved_speakers":
                int(len(names)),

            "hard_dominant_speaker":
                dominant_name,

            "hard_dominant_speaker_share":
                dominant_share,

            "hard_top2_speaker_share":
                top2_share,

            "hard_normalized_speaker_entropy":
                norm_entropy,

            "hard_speaker_hhi":
                hhi,

            "hard_top1_dominant_speaker":
                top1_dom_name,

            "hard_top1_dominant_speaker_share":
                top1_dom_share,

            "hard_mean_unique_speakers_per_frame":
                float(frame_unique.mean()),
        }

    neigh = matching_set[
        best.indices
    ].mean(dim=1)
    out_feats = query_seq + float(gamma) * (neigh - query_seq)
    debug = {
        "hard_topk": int(topk),
        "hard_gamma": float(gamma),
        "mean_top1_distance": float(best.values[:, 0].mean().item()),
        "mean_knn_minus_query_norm": float(torch.norm(neigh - query_seq, dim=-1).mean().item()),
        "mean_out_minus_query_norm": float(torch.norm(out_feats - query_seq, dim=-1).mean().item()),
    }

    debug.update(
        provenance_stats
    )

    return out_feats, debug


def main():
    args = parse_args()
    print("[V4-ARGS]")
    print(json.dumps({
        "experiment": args.experiment,
        "alpha_n": args.alpha_n,
        "topk": args.topk,
        "hard_blend_gamma": args.hard_blend_gamma,
    }, indent=2))

    args.out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    vocoder, h = build_hifigan(args.hifigan_ckpt, args.hifigan_cfg, device)
    wavlm = build_wavlm(device)
    knn = KNeighborsVC(wavlm=wavlm, hifigan=vocoder, hifigan_cfg=h, device=device)

    Pn = None
    if args.U_nat is not None:
        Pn = np.load(args.U_nat).astype(np.float32)

    bank_cache: Dict[str, np.ndarray] = {}
    out_pairs = args.out_root / f"pairs_{args.experiment}.csv"
    debug_rows = []

    done = skipped = failed = 0
    diagnostics_file = args.out_root / "conversions.jsonl"
    if diagnostics_file.exists():
        raise FileExistsError("Choose a fresh output directory for conversion diagnostics")
    with diagnostics_file.open("x", encoding="utf-8", buffering=1) as records, out_pairs.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["src_wav", "cv_wav", "src_acc", "tgt_acc", "utt_id", "experiment"])

        for i, job in enumerate(iter_jobs(args.jobs_csv), start=1):
            if args.max_jobs > 0 and i > args.max_jobs:
                break

            src_wav = Path(job["src_wav"])
            if not src_wav.is_absolute() and args.wav_root is not None:
                src_wav = args.wav_root / src_wav
            tgt_acc = str(job["tgt_acc"])
            src_acc = str(job.get("src_acc", ""))
            utt_id = str(job.get("utt_id", src_wav.stem))

            out_dir = args.out_root / "wav"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_wav = out_dir / f"{utt_id.replace('/', '_')}__{args.experiment}__to_{tgt_acc}.wav"

            started = time.perf_counter()
            diag = empty_diagnostics(args.uot_solver, args.experiment != "no_uot")
            diag.update(utt_id=utt_id, src_acc=src_acc, tgt_acc=tgt_acc, src_wav=str(src_wav),
                        output=str(out_wav), failure_policy=args.uot_failure_policy or
                        ("legacy-compatible" if args.uot_solver=="legacy" else "error"))
            if device.type=="cuda":
                torch.cuda.reset_peak_memory_stats(device)
            if args.skip_existing and out_wav.exists() and out_wav.stat().st_size > 1024:
                writer.writerow([str(src_wav), str(out_wav), src_acc, tgt_acc, utt_id, args.experiment])
                diag["generation_status"]="SKIPPED_EXISTING"
                records.write(json.dumps(diag,allow_nan=False)+"\n")
                skipped += 1
                continue

            try:
                info = torchaudio.info(str(src_wav))
                secs = float(info.num_frames) / float(info.sample_rate)

                Z_src_t = knn.get_features(str(src_wav)).to(device).float().contiguous()
                Z_src_np = Z_src_t.detach().cpu().numpy().astype(np.float32)

                Bn = load_bank(args.bank_dir, tgt_acc, bank_cache)
                try:
                    Z_edit_np = maybe_uot(Z_src_np, Bn, Pn, args, diag, device)
                    if diag["uot_converged"] is False and args.uot_failure_policy is not None:
                        raise AlignmentFailure(diag["uot_status"])
                except AlignmentFailure:
                    if args.uot_failure_policy != "no-edit":
                        raise
                    Z_edit_np = Z_src_np
                    diag["used_no_edit_fallback"] = True
                diag["mean_stage1_shift_norm"] = float(np.linalg.norm(Z_edit_np-Z_src_np,axis=1).mean())
                Z_edit_t = torch.from_numpy(Z_edit_np).float().to(device)

                dbg = {
                    "utt_id": utt_id,
                    "src_acc": src_acc,
                    "tgt_acc": tgt_acc,
                    "mean_edit_minus_src_norm": float(torch.norm(Z_edit_t - Z_src_t, dim=-1).mean().item()),
                }

                with torch.inference_mode():
                    if args.experiment == "no_knn":
                        Z_final_t = Z_edit_t

                    else:
                        M_t = torch.from_numpy(Bn[:: max(1, args.match_stride)]).float().to(device)
                        query = Z_edit_t if args.experiment != "no_uot" else Z_src_t
                        provenance_speakers = (
                        _load_provenance_speakers(
                            args.bank_dir,
                            tgt_acc,
                            max(
                                1,
                                args.match_stride,
                            ),
                        )
                    )

                    Z_final_t, hd = hard_retrieve_features(
                        query_seq=query,
                        matching_set=M_t,
                        topk=args.topk,
                        gamma=args.hard_blend_gamma,
                        target_duration=secs,
                        sr=h.sampling_rate,
                        hop_length=int(
                            getattr(
                                h,
                                "hop_length",
                                320,
                            )
                        ),
                        device=device,
                        speaker_ids=provenance_speakers,
                    )

                    dbg.update(hd)

                    # ----------------------------------------
                    # Write one compact provenance record
                    # per conversion.
                    # ----------------------------------------

                    trace_path = (
                        args.out_root
                        / "retrieval_provenance.csv"
                    )

                    trace_path.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    src_path_obj = Path(src_wav)

                    if (
                        src_path_obj.parent.name.lower()
                        in {"wav", "wav16", "wavs"}
                    ):
                        source_speaker = (
                            src_path_obj
                            .parent
                            .parent
                            .name
                        )
                    else:
                        source_speaker = (
                            src_path_obj
                            .parent
                            .name
                        )

                    trace_row = {
                        "src_wav": str(src_wav),
                        "source_speaker":
                            source_speaker,
                        "utt_id": str(utt_id),
                        "src_acc": str(src_acc),
                        "tgt_acc": str(tgt_acc),
                        "experiment":
                            str(args.experiment),

                        "hard_n_query_frames":
                            hd.get(
                                "hard_n_query_frames"
                            ),

                        "hard_n_assignments":
                            hd.get(
                                "hard_n_assignments"
                            ),

                        "hard_available_speakers":
                            hd.get(
                                "hard_available_speakers"
                            ),

                        "hard_unique_retrieved_speakers":
                            hd.get(
                                "hard_unique_retrieved_speakers"
                            ),

                        "hard_dominant_speaker":
                            hd.get(
                                "hard_dominant_speaker"
                            ),

                        "hard_dominant_speaker_share":
                            hd.get(
                                "hard_dominant_speaker_share"
                            ),

                        "hard_top2_speaker_share":
                            hd.get(
                                "hard_top2_speaker_share"
                            ),

                        "hard_normalized_speaker_entropy":
                            hd.get(
                                "hard_normalized_speaker_entropy"
                            ),

                        "hard_speaker_hhi":
                            hd.get(
                                "hard_speaker_hhi"
                            ),

                        "hard_top1_dominant_speaker":
                            hd.get(
                                "hard_top1_dominant_speaker"
                            ),

                        "hard_top1_dominant_speaker_share":
                            hd.get(
                                "hard_top1_dominant_speaker_share"
                            ),

                        "hard_mean_unique_speakers_per_frame":
                            hd.get(
                                "hard_mean_unique_speakers_per_frame"
                            ),
                    }

                    fields = list(
                        trace_row.keys()
                    )

                    need_header = (
                        not trace_path.exists()
                        or trace_path.stat().st_size == 0
                    )

                    with open(
                        trace_path,
                        "a",
                        newline="",
                    ) as tf:

                        tw = csv.DictWriter(
                            tf,
                            fieldnames=fields,
                        )

                        if need_header:
                            tw.writeheader()

                        tw.writerow(
                            trace_row
                        )

                    y = vocoder(Z_final_t.unsqueeze(0))

                _save_with_limiter(y, h.sampling_rate, out_wav)
                writer.writerow([str(src_wav), str(out_wav), src_acc, tgt_acc, utt_id, args.experiment])

                if args.save_debug_json:
                    debug_rows.append(dbg)

                diag.update(generation_success=True, generation_status="GENERATION_SUCCESS")
                done += 1
                if args.log_every > 0 and i % args.log_every == 0:
                    print(f"[{args.experiment}] {i} processed | ok={done} skip={skipped} fail={failed}")

            except Exception as e:
                diag.update(generation_status="GENERATION_FAILED", error=str(e))
                failed += 1
                print(f"[{args.experiment}] failed on {src_wav} -> {tgt_acc}: {e}", file=sys.stderr)

            finally:
                diag["runtime_s"] = time.perf_counter()-started
                diag["peak_cpu_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                diag["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
                records.write(json.dumps(diag,allow_nan=False)+"\n")

    meta = {
        "uot_solver": args.uot_solver,
        "uot_failure_policy": args.uot_failure_policy or ("legacy-compatible" if args.uot_solver=="legacy" else "error"),
        "experiment": args.experiment,
        "jobs_csv": str(args.jobs_csv),
        "bank_dir": str(args.bank_dir),
        "U_nat": None if args.U_nat is None else str(args.U_nat),
        "alpha_n": args.alpha_n,
        "reg": args.reg,
        "reg_m": args.reg_m,
        "downsample": args.downsample,
        "match_stride": args.match_stride,
        "topk": args.topk,
        "hard_blend_gamma": args.hard_blend_gamma,
        "done": done,
        "skipped": skipped,
        "failed": failed,
    }
    (args.out_root / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if args.save_debug_json and debug_rows:
        (args.out_root / "debug_stats.json").write_text(json.dumps(debug_rows, indent=2), encoding="utf-8")

    print(json.dumps(meta, indent=2))
    print(f"[DONE] pairs csv: {out_pairs}")
    if failed:
        raise SystemExit(f"Incomplete conversion: failed={failed}")


if __name__ == "__main__":
    main()
