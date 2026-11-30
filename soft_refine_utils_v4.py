#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SoftRefineResult:
    out: torch.Tensor
    total_delta: torch.Tensor
    gate: torch.Tensor
    gate_conf: torch.Tensor
    weights: torch.Tensor
    agg_residual: torch.Tensor
    ac_part: torch.Tensor
    orth_part: torch.Tensor
    debug_stats: Dict[str, float]


def _as_tensor(x, like: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        t = x
    else:
        t = torch.as_tensor(x)
    if like is not None:
        t = t.to(device=like.device, dtype=like.dtype)
    return t


def _safe_softmax_from_scores(scores: torch.Tensor, temp: float = 1.0, dim: int = -1) -> torch.Tensor:
    temp = max(float(temp), 1e-6)
    z = scores / temp
    z = z - z.max(dim=dim, keepdim=True).values
    return torch.softmax(z, dim=dim)


def _entropy_confidence(weights: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    w = weights.clamp_min(eps)
    ent = -(w * w.log()).sum(dim=-1, keepdim=True)
    k = w.size(-1)
    ent_max = math.log(max(int(k), 2))
    conf = 1.0 - ent / max(ent_max, eps)
    return conf.clamp(0.0, 1.0)


def compute_soft_gate(
    weights: torch.Tensor,
    gate_mode: str = "none",
    gate_floor: float = 0.0,
    entropy_power: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    conf = _entropy_confidence(weights)

    gate_floor = float(gate_floor)
    entropy_power = float(entropy_power)

    if gate_mode == "none":
        gate = torch.ones_like(conf)
    elif gate_mode == "entropy":
        gate = conf
    elif gate_mode == "floor":
        gate = gate_floor + (1.0 - gate_floor) * conf
    elif gate_mode == "floor_power":
        gate = gate_floor + (1.0 - gate_floor) * conf.pow(entropy_power)
    else:
        raise ValueError(f"Unknown gate_mode: {gate_mode}")

    gate = gate.clamp(0.0, 1.0)
    return gate, conf


def _project_to_subspace(x: torch.Tensor, U_nat: Optional[torch.Tensor]) -> torch.Tensor:
    if U_nat is None:
        return torch.zeros_like(x)
    U_nat = _as_tensor(U_nat, like=x)
    return (x @ U_nat) @ U_nat.transpose(0, 1)


def _subspace_coeffs(x: torch.Tensor, U_nat: Optional[torch.Tensor]) -> torch.Tensor:
    if U_nat is None:
        return x
    U_nat = _as_tensor(U_nat, like=x)
    return x @ U_nat


def _slice_topk(knn_embs: torch.Tensor, knn_dists: torch.Tensor, cand_k: Optional[int]):
    if cand_k is None:
        return knn_embs, knn_dists
    cand_k = int(cand_k)
    k_eff = min(cand_k, knn_embs.size(1))
    return knn_embs[:, :k_eff, :], knn_dists[:, :k_eff]


def _chunked_topk_from_bank(
    query_feats: torch.Tensor,
    bank_feats: torch.Tensor,
    cand_k: int,
    query_chunk: int = 128,
    rank_mode: str = "full",
    rank_mix: float = 0.7,
    U_nat: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    rank_mode:
      - full   : rank in full embedding space
      - accent : rank in accent-sensitive subspace coefficients
      - mixed  : mixed similarity = (1-rank_mix)*full + rank_mix*accent
    """
    if query_feats.ndim != 2 or bank_feats.ndim != 2:
        raise ValueError(f"query_feats and bank_feats must be 2D, got {query_feats.shape}, {bank_feats.shape}")

    T, D = query_feats.shape
    N, D2 = bank_feats.shape
    if D != D2:
        raise ValueError(f"dim mismatch: query={query_feats.shape}, bank={bank_feats.shape}")

    k_eff = min(int(cand_k), N)
    if k_eff <= 0:
        raise ValueError(f"effective cand_k <= 0, cand_k={cand_k}, bank_size={N}")

    q_full = F.normalize(query_feats, dim=-1)
    b_full = F.normalize(bank_feats, dim=-1)

    use_accent = (rank_mode in {"accent", "mixed"}) and (U_nat is not None)
    if use_accent:
        q_ac = F.normalize(_subspace_coeffs(query_feats, U_nat), dim=-1)
        b_ac = F.normalize(_subspace_coeffs(bank_feats, U_nat), dim=-1)
    else:
        q_ac = None
        b_ac = None

    all_knn_embs = []
    all_knn_dists = []

    chunk = max(1, int(query_chunk))
    for s in range(0, T, chunk):
        e = min(T, s + chunk)

        sim_full = q_full[s:e] @ b_full.transpose(0, 1)

        if rank_mode == "full" or not use_accent:
            sim = sim_full
        elif rank_mode == "accent":
            sim = q_ac[s:e] @ b_ac.transpose(0, 1)
        elif rank_mode == "mixed":
            sim_ac = q_ac[s:e] @ b_ac.transpose(0, 1)
            sim = (1.0 - float(rank_mix)) * sim_full + float(rank_mix) * sim_ac
        else:
            raise ValueError(f"Unknown rank_mode: {rank_mode}")

        topv, topi = sim.topk(k=k_eff, dim=-1, largest=True)
        dists = 1.0 - topv
        neigh = bank_feats[topi]
        all_knn_embs.append(neigh)
        all_knn_dists.append(dists)

    return torch.cat(all_knn_embs, dim=0), torch.cat(all_knn_dists, dim=0)


def _temporal_smooth_features(x: torch.Tensor, kernel) -> torch.Tensor:
    if kernel is None:
        return x
    k = torch.as_tensor(kernel, dtype=x.dtype, device=x.device)
    k = k / k.sum().clamp_min(1e-8)
    pad = int(k.numel() // 2)
    xt = x.transpose(0, 1).unsqueeze(0)
    weight = k.view(1, 1, -1).repeat(xt.size(1), 1, 1)
    sm = F.conv1d(xt, weight, padding=pad, groups=xt.size(1))
    return sm.squeeze(0).transpose(0, 1).contiguous()


def soft_refine_v4(
    *,
    src: Optional[torch.Tensor],
    query_edit: torch.Tensor,
    knn_embs: torch.Tensor,
    knn_dists: torch.Tensor,
    U_nat: Optional[torch.Tensor] = None,
    beta: float = 0.5,
    cand_k: Optional[int] = 2,
    softmax_temp: float = 0.25,
    gate_mode: str = "none",
    gate_floor: float = 0.0,
    entropy_power: float = 1.0,
    projector_mode: str = "accent",
    lambda_ac: float = 1.5,
    lambda_orth: float = 0.01,
    rank_mode: str = "full",
    rank_mix: float = 0.7,
) -> SoftRefineResult:
    query_edit = _as_tensor(query_edit)
    knn_embs = _as_tensor(knn_embs, like=query_edit)
    knn_dists = _as_tensor(knn_dists, like=query_edit)
    src = _as_tensor(src, like=query_edit) if src is not None else None
    U_nat = _as_tensor(U_nat, like=query_edit) if U_nat is not None else None

    knn_embs, knn_dists = _slice_topk(knn_embs, knn_dists, cand_k)

    cand_residual = knn_embs - query_edit.unsqueeze(1)

    soft_scores = -knn_dists
    weights = _safe_softmax_from_scores(soft_scores, temp=softmax_temp, dim=-1)

    agg_residual = torch.sum(weights.unsqueeze(-1) * cand_residual, dim=1)

    ac_base = _project_to_subspace(agg_residual, U_nat) if U_nat is not None else agg_residual
    orth_base = agg_residual - ac_base if U_nat is not None else torch.zeros_like(agg_residual)

    if projector_mode == "accent":
        ac_part = float(lambda_ac) * ac_base
        orth_part = float(lambda_orth) * orth_base
    elif projector_mode == "identity":
        ac_part = float(lambda_orth) * ac_base
        orth_part = float(lambda_ac) * orth_base
    else:
        raise ValueError(f"Unknown projector_mode: {projector_mode}")

    projected_residual = ac_part + orth_part

    gate, gate_conf = compute_soft_gate(
        weights=weights,
        gate_mode=gate_mode,
        gate_floor=gate_floor,
        entropy_power=entropy_power,
    )

    total_delta = gate * (float(beta) * projected_residual)
    out = query_edit + total_delta

    gated_ac_delta = gate * (float(beta) * ac_part)
    gated_orth_delta = gate * (float(beta) * orth_part)

    eps = 1e-8
    weights_clamped = weights.clamp_min(eps)
    weights_entropy = -(weights_clamped * weights_clamped.log()).sum(dim=-1)

    debug_stats: Dict[str, float] = {
        "mean_gate": float(gate.mean().item()),
        "mean_gate_conf": float(gate_conf.mean().item()),
        "mean_weights_entropy": float(weights_entropy.mean().item()),
        "mean_weights_max": float(weights.max(dim=-1).values.mean().item()),
        "mean_agg_residual_norm": float(agg_residual.norm(dim=-1).mean().item()),
        "mean_ac_delta_norm": float(gated_ac_delta.norm(dim=-1).mean().item()),
        "mean_orth_delta_norm": float(gated_orth_delta.norm(dim=-1).mean().item()),
        "mean_total_delta_norm": float(total_delta.norm(dim=-1).mean().item()),
        "mean_knn_minus_query_norm": float(cand_residual.norm(dim=-1).mean().item()),
        "rank_mode_full_0_accent_1_mixed_2": float({"full": 0, "accent": 1, "mixed": 2}[rank_mode]),
        "rank_mix": float(rank_mix),
    }

    if src is not None:
        debug_stats["mean_edit_minus_src_norm"] = float((query_edit - src).norm(dim=-1).mean().item())
    else:
        debug_stats["mean_edit_minus_src_norm"] = float("nan")

    return SoftRefineResult(
        out=out,
        total_delta=total_delta,
        gate=gate,
        gate_conf=gate_conf,
        weights=weights,
        agg_residual=agg_residual,
        ac_part=ac_part,
        orth_part=orth_part,
        debug_stats=debug_stats,
    )


@torch.inference_mode()
def soft_residual_refine(
    *,
    src_feats: torch.Tensor,
    edit_feats: torch.Tensor,
    bank_feats: torch.Tensor,
    U_or_P_ac: Optional[torch.Tensor] = None,
    beta: float = 0.5,
    cand_k: int = 2,
    lambda_ac: float = 1.5,
    lambda_orth: float = 0.01,
    gate_mode: str = "none",
    gate_floor: float = 0.0,
    entropy_power: float = 1.0,
    projector_mode: str = "accent",
    rank_mode: str = "full",
    rank_mix: float = 0.7,
    smooth_kernel=None,
    query_chunk: int = 128,
    softmax_temp: float = 0.25,
    return_debug: bool = False,
):
    src_feats = _as_tensor(src_feats)
    edit_feats = _as_tensor(edit_feats, like=src_feats)
    bank_feats = _as_tensor(bank_feats, like=src_feats)
    U_or_P_ac = _as_tensor(U_or_P_ac, like=src_feats) if U_or_P_ac is not None else None

    knn_embs, knn_dists = _chunked_topk_from_bank(
        query_feats=edit_feats,
        bank_feats=bank_feats,
        cand_k=cand_k,
        query_chunk=query_chunk,
        rank_mode=rank_mode,
        rank_mix=rank_mix,
        U_nat=U_or_P_ac,
    )

    result = soft_refine_v4(
        src=src_feats,
        query_edit=edit_feats,
        knn_embs=knn_embs,
        knn_dists=knn_dists,
        U_nat=U_or_P_ac,
        beta=beta,
        cand_k=cand_k,
        softmax_temp=softmax_temp,
        gate_mode=gate_mode,
        gate_floor=gate_floor,
        entropy_power=entropy_power,
        projector_mode=projector_mode,
        lambda_ac=lambda_ac,
        lambda_orth=lambda_orth,
        rank_mode=rank_mode,
        rank_mix=rank_mix,
    )

    out = result.out
    debug = dict(result.debug_stats)

    if smooth_kernel is not None:
        out = _temporal_smooth_features(out, smooth_kernel)
        final_delta = out - edit_feats
        debug["mean_total_delta_norm"] = float(final_delta.norm(dim=-1).mean().item())
        debug["mean_out_minus_query_norm"] = float(final_delta.norm(dim=-1).mean().item())
        debug["used_smoothing"] = 1.0
    else:
        debug["mean_out_minus_query_norm"] = float((out - edit_feats).norm(dim=-1).mean().item())
        debug["used_smoothing"] = 0.0

    if return_debug:
        return out, debug
    return out
