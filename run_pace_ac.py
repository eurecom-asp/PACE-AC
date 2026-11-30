#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import argparse
import time
import resource
from uot_solvers import AlignmentFailure, empty_diagnostics
from uot_options import add_solver_options
from pace_ac.pipeline import defaults
import csv
import json
import sys
from pathlib import Path
from functools import lru_cache
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from convert_with_vocoder import build_hifigan, build_wavlm, _save_with_limiter
from matcher import KNeighborsVC, fast_cosine_dist
from soft_refine_utils_v4 import soft_residual_refine
from uot_utils import selective_uot_align

SMOOTH_KERNEL = [1.0, 2.0, 3.0, 2.0, 1.0]


def parse_args():
    ap = argparse.ArgumentParser(description="PACE-AC: explicitly select archived V4 or manuscript specification")
    ap.add_argument("--profile", default=defaults()["profile"], choices=["historical-v4", "manuscript"])
    ap.add_argument("--wav-root", type=Path, default=None, help="Resolve relative src_wav paths in jobs CSV")
    ap.add_argument("--retrieval-space", choices=["full", "accent"], default=None)
    ap.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=[
            "full",
            "no_uot",
            "no_knn",
            "full_space_uot",
            "soft_residual",
            "soft_residual_smooth",
            "full_space_soft",
        ],
    )
    ap.add_argument("--jobs_csv", type=Path, required=True)
    ap.add_argument("--bank_dir", type=Path, required=True)
    ap.add_argument("--out_root", type=Path, required=True)

    ap.add_argument("--U_nat", type=Path, default=None)

    ap.add_argument("--alpha_n", type=float, default=None)
    ap.add_argument("--reg", type=float, default=None)
    ap.add_argument("--reg_m", type=float, default=None)
    ap.add_argument("--downsample", type=int, default=None)

    ap.add_argument("--match_stride", type=int, default=None)
    ap.add_argument("--topk", type=int, default=None)
    ap.add_argument("--hard_blend_gamma", type=float, default=None)

    # soft refinement knobs
    ap.add_argument("--soft_beta", type=float, default=0.5)
    ap.add_argument("--soft_cand_k", type=int, default=2)
    ap.add_argument("--soft_tau", type=float, default=0.25)
    ap.add_argument("--soft_lambda_ac", type=float, default=1.5)
    ap.add_argument("--soft_lambda_orth", type=float, default=0.01)
    ap.add_argument("--soft_query_chunk", type=int, default=128)

    ap.add_argument(
        "--soft_gate_mode",
        type=str,
        default="none",
        choices=["entropy", "none", "floor", "floor_power"],
    )
    ap.add_argument("--soft_gate_floor", type=float, default=0.0)
    ap.add_argument("--soft_entropy_power", type=float, default=1.0)

    ap.add_argument(
        "--soft_projector_mode",
        type=str,
        default="accent",
        choices=["accent", "identity"],
    )
    ap.add_argument(
        "--soft_rank_mode",
        type=str,
        default="full",
        choices=["full", "accent", "mixed"],
    )
    ap.add_argument("--soft_rank_mix", type=float, default=0.7)

    ap.add_argument("--hifigan_ckpt", type=Path, default=Path(os.environ.get("PACE_HIFIGAN_CKPT",Path(__file__).resolve().parent / "checkpoints/prematch_g_02500000.pt")))
    ap.add_argument("--hifigan_cfg", type=Path, default=Path(__file__).resolve().parent / "hifigan/config_v1_wavlm.json")
    ap.add_argument("--device", type=str, default="cuda")

    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--max_jobs", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    add_solver_options(ap)
    ap.add_argument("--hash-outputs", action="store_true", help="Record a SHA256 for each completed WAV.")
    ap.add_argument("--save_debug_json", action="store_true")
    args = ap.parse_args()
    legacy = args.profile == "historical-v4"
    profile = defaults(args.profile)
    for field in ("alpha_n", "downsample", "match_stride", "retrieval_space", "topk", "reg", "reg_m", "hard_blend_gamma"):
        if getattr(args, field) is None:
            setattr(args, field, profile[field])
    args.cost_mode = "legacy" if legacy else "squared_euclidean"
    if legacy and args.retrieval_space != "full":
        ap.error("historical-v4 uses full-space retrieval; choose manuscript for accent-space retrieval")
    if not legacy and args.experiment not in {"full", "no_uot", "no_knn"}:
        ap.error("manuscript profile supports full/no_uot/no_knn; use --retrieval-space full for its full-space retrieval ablation")
    if args.U_nat is None and (args.experiment not in {"no_uot", "full_space_uot", "full_space_soft"} or args.retrieval_space == "accent"):
        ap.error("--U_nat is required for subspace editing/retrieval")
    if not (0 <= args.alpha_n <= 1 and 0 <= args.hard_blend_gamma <= 1):
        ap.error("alpha and gamma must lie in [0,1]")
    if min(args.downsample, args.match_stride, args.topk) < 1:
        ap.error("strides and topk must be positive")
    if args.skip_existing:
        ap.error("--skip_existing disabled in release to avoid silently mixing experiment configurations; use a new output directory")
    return args


def iter_jobs(csv_path: Path) -> Iterable[dict]:
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row:
                yield row


def load_bank(bank_dir: Path, tgt_acc: str, cache: Dict[str, np.ndarray]) -> np.ndarray:
    if tgt_acc in cache:
        return cache[tgt_acc]
    candidates = []
    candidates.extend(sorted(bank_dir.glob(f"bank_nat_{tgt_acc}.npy")))
    candidates.extend(sorted(bank_dir.glob(f"bank_*_{tgt_acc}.npy")))
    if not candidates:
        raise FileNotFoundError(f"No bank file found for tgt_acc={tgt_acc} under {bank_dir}")
    arr = np.load(candidates[0]).astype(np.float32)
    if arr.ndim != 2:
        raise RuntimeError(f"bank file has invalid shape: {candidates[0]} -> {arr.shape}")
    cache[tgt_acc] = arr
    return arr


def maybe_uot(Z_np: np.ndarray, Bn: np.ndarray, Pn: np.ndarray | None, args, diagnostics=None, device="cpu") -> np.ndarray:
    if args.experiment == "no_uot":
        return Z_np
    if args.experiment in {"full", "no_knn", "soft_residual", "soft_residual_smooth"}:
        return selective_uot_align(
            Z_np, Bn, Pn,
            reg=args.reg, reg_m=args.reg_m,
            solver=args.uot_solver, diagnostics=diagnostics, device=device,
            downsample=args.downsample, alpha=args.alpha_n, cost_mode=args.cost_mode
        )
    if args.experiment in {"full_space_uot", "full_space_soft"}:
        return selective_uot_align(
            Z_np, Bn, None,
            reg=args.reg, reg_m=args.reg_m,
            solver=args.uot_solver, diagnostics=diagnostics, device=device,
            downsample=args.downsample, alpha=args.alpha_n, cost_mode=args.cost_mode
        )
    raise ValueError(args.experiment)


def maybe_resample_features(query_seq: torch.Tensor, target_duration: float, sr: int, hop_length: int) -> torch.Tensor:
    target_samples = int(target_duration * sr)
    target_frames = target_samples / float(hop_length)
    scale_factor = target_frames / float(query_seq.shape[0])
    if scale_factor > 0:
        query_seq = F.interpolate(
            query_seq.T.unsqueeze(0),
            scale_factor=scale_factor,
            mode="linear",
            align_corners=False,
        ).squeeze(0).T
    return query_seq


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
    basis: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    query_seq = query_seq.to(device)
    matching_set = matching_set.to(device)
    query_seq = maybe_resample_features(query_seq, target_duration, sr, hop_length)
    # V4: unchanged full-space cosine. Manuscript: only the ranking uses the basis.
    q_rank = query_seq if basis is None else query_seq @ basis.to(device)
    b_rank = matching_set if basis is None else matching_set @ basis.to(device)
    dists = fast_cosine_dist(q_rank, b_rank, device=device)
    if dists.shape[1] < topk:
        raise ValueError(f"Only {dists.shape[1]} reference frames remain after striding for topk={topk}. Supply more reference audio.")
    best = dists.topk(k=topk, largest=False, dim=-1)
    neigh = matching_set[best.indices].mean(dim=1)
    out_feats = query_seq + float(gamma) * (neigh - query_seq)
    debug = {
        "hard_topk": int(topk),
        "hard_gamma": float(gamma),
        "mean_top1_distance": float(best.values[:, 0].mean().item()),
        "mean_knn_minus_query_norm": float(torch.norm(neigh - query_seq, dim=-1).mean().item()),
        "mean_out_minus_query_norm": float(torch.norm(out_feats - query_seq, dim=-1).mean().item()),
    }
    return out_feats, debug


@torch.inference_mode()
def run_soft_refine(Z_src_t, Z_edit_t, Bn, Pn, device, args, use_smoothing: bool, projector_mode: str):
    M_t = torch.from_numpy(Bn[:: max(1, args.match_stride)]).float().to(device)
    kernel = SMOOTH_KERNEL if use_smoothing else None
    out, debug = soft_residual_refine(
        src_feats=Z_src_t,
        edit_feats=Z_edit_t,
        bank_feats=M_t,
        U_or_P_ac=torch.from_numpy(Pn).float().to(device) if Pn is not None else None,
        beta=args.soft_beta,
        cand_k=args.soft_cand_k,
        lambda_ac=args.soft_lambda_ac,
        lambda_orth=args.soft_lambda_orth,
        gate_mode=args.soft_gate_mode,
        gate_floor=args.soft_gate_floor,
        entropy_power=args.soft_entropy_power,
        projector_mode=projector_mode,
        rank_mode=args.soft_rank_mode,
        rank_mix=args.soft_rank_mix,
        smooth_kernel=kernel,
        query_chunk=args.soft_query_chunk,
        softmax_temp=args.soft_tau,
        return_debug=True,
    )
    return out, debug


def main():
    args = parse_args()
    print("[PACE-AC-ARGS]")
    print(json.dumps({
        "experiment": args.experiment,
        "alpha_n": args.alpha_n,
        "topk": args.topk,
        "hard_blend_gamma": args.hard_blend_gamma,
        "soft_beta": args.soft_beta,
        "soft_cand_k": args.soft_cand_k,
        "soft_tau": args.soft_tau,
        "soft_gate_mode": args.soft_gate_mode,
        "soft_projector_mode": args.soft_projector_mode,
        "soft_rank_mode": args.soft_rank_mode,
        "soft_rank_mix": args.soft_rank_mix,
    }, indent=2))

    args.out_root.mkdir(parents=True, exist_ok=True)
    if (args.out_root / "run_meta.json").exists() or any((args.out_root / "wav").glob("*.wav")):
        raise FileExistsError("Output contains an earlier run; choose a fresh directory")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    vocoder, h = build_hifigan(args.hifigan_ckpt, args.hifigan_cfg, device)
    wavlm = build_wavlm(device)
    knn = KNeighborsVC(wavlm=wavlm, hifigan=vocoder, hifigan_cfg=h, device=device)

    Pn = None
    if args.U_nat is not None:
        Pn = np.load(args.U_nat, allow_pickle=False).astype(np.float32)
        if Pn.ndim != 2 or Pn.shape[0] != 1024 or not np.isfinite(Pn).all():
            raise ValueError("Invalid 1024-dimensional accent basis")
        if args.retrieval_space == "accent" and Pn.shape[1] == 1024:
            raise ValueError("Manuscript retrieval needs a basis [1024,r], not a square projector")

    @lru_cache(maxsize=1)
    def source_features(path):
        # The fixed protocol groups the five targets of each source together.
        return knn.get_features(str(path)).to(device).float().contiguous()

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

                Z_src_t = source_features(src_wav)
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

                    elif args.experiment == "soft_residual":
                        Z_final_t, sd = run_soft_refine(
                            Z_src_t, Z_edit_t, Bn, Pn, device, args,
                            use_smoothing=False,
                            projector_mode=args.soft_projector_mode,
                        )
                        dbg.update(sd)

                    elif args.experiment == "soft_residual_smooth":
                        Z_final_t, sd = run_soft_refine(
                            Z_src_t, Z_edit_t, Bn, Pn, device, args,
                            use_smoothing=True,
                            projector_mode=args.soft_projector_mode,
                        )
                        dbg.update(sd)

                    elif args.experiment == "full_space_soft":
                        Z_final_t, sd = run_soft_refine(
                            Z_src_t, Z_edit_t, Bn, Pn, device, args,
                            use_smoothing=False,
                            projector_mode="identity",
                        )
                        dbg.update(sd)

                    else:
                        M_t = torch.from_numpy(Bn[:: max(1, args.match_stride)]).float().to(device)
                        query = Z_edit_t if args.experiment != "no_uot" else Z_src_t
                        Z_final_t, hd = hard_retrieve_features(
                            query_seq=query,
                            matching_set=M_t,
                            topk=args.topk,
                            gamma=args.hard_blend_gamma,
                            target_duration=secs,
                            sr=h.sampling_rate,
                            hop_length=int(getattr(h, "hop_length", 320)),
                            device=device,
                            basis=torch.from_numpy(Pn).float() if args.retrieval_space == "accent" else None,
                        )
                        dbg.update(hd)

                    y = vocoder(Z_final_t.unsqueeze(0))

                _save_with_limiter(y, h.sampling_rate, out_wav)
                writer.writerow([str(src_wav), str(out_wav), src_acc, tgt_acc, utt_id, args.experiment])

                if args.save_debug_json:
                    debug_rows.append(dbg)

                if getattr(args, "hash_outputs", False):
                    from pace_ac.assets import digest
                    diag["wav_sha256"] = digest(out_wav)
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
        "profile": args.profile,
        "retrieval_space": args.retrieval_space,
        "uot_cost_mode": args.cost_mode,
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
        "soft_beta": args.soft_beta,
        "soft_cand_k": args.soft_cand_k,
        "soft_tau": args.soft_tau,
        "soft_lambda_ac": args.soft_lambda_ac,
        "soft_lambda_orth": args.soft_lambda_orth,
        "soft_gate_mode": args.soft_gate_mode,
        "soft_projector_mode": args.soft_projector_mode,
        "soft_gate_floor": args.soft_gate_floor,
        "soft_entropy_power": args.soft_entropy_power,
        "soft_rank_mode": args.soft_rank_mode,
        "soft_rank_mix": args.soft_rank_mix,
        "done": done,
        "skipped": skipped,
        "failed": failed,
    }
    (args.out_root / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if args.save_debug_json and debug_rows:
        (args.out_root / "debug_stats.json").write_text(json.dumps(debug_rows, indent=2), encoding="utf-8")

    print(json.dumps(meta, indent=2))
    print(f"[DONE] pairs csv: {out_pairs}")
    if failed or not done:
        raise SystemExit(f"Incomplete conversion: done={done}, failed={failed}")


if __name__ == "__main__":
    main()
