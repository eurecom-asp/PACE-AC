# -*- coding: utf-8 -*-
# scripts/uot_utils.py
import numpy as np
import torch

def toP(U_or_P: np.ndarray) -> np.ndarray:
    """Convert a basis or square projector to a square projector."""
    P = U_or_P.astype(np.float32, copy=False)
    if P.ndim == 2 and P.shape[0] == P.shape[1]:
        return P

    return (P @ P.T).astype(np.float32, copy=False)

def project(Z: np.ndarray, U_or_P: np.ndarray | None) -> np.ndarray:
    if U_or_P is None:
        return Z
    P = toP(U_or_P)

    return (Z.astype(np.float32, copy=False) @ P)

def uot_barycentric(
    Zq: np.ndarray, Zm: np.ndarray, Ys: np.ndarray,
    reg: float = 0.1, reg_m: float = 1.0,
    chunk: int | None = None,
    cost_mode: str = "legacy", solver="legacy", diagnostics=None, device="cpu"
) -> np.ndarray:
    """Transport synthesis values according to the cost between query and matching frames."""
    Zq = Zq.astype(np.float32, copy=False)
    Zm = Zm.astype(np.float32, copy=False)
    Ys = Ys.astype(np.float32, copy=False)

    import ot
    if cost_mode not in {"legacy", "squared_euclidean"}:
        raise ValueError(f"Unknown cost mode: {cost_mode}")
    power = 2 if cost_mode == "legacy" else 1
    if chunk is None:
        C = ot.dist(Zq, Zm, metric="sqeuclidean") ** power
    else:
        C = np.zeros((Zq.shape[0], Zm.shape[0]), dtype=np.float32)
        for j in range(0, Zm.shape[0], chunk):
            C[:, j:j+chunk] = ot.dist(Zq, Zm[j:j+chunk], metric="sqeuclidean") ** power

    a = np.full(Zq.shape[0], 1.0 / max(1, Zq.shape[0]), dtype=np.float32)
    b = np.full(Zm.shape[0], 1.0 / max(1, Zm.shape[0]), dtype=np.float32)
    if diagnostics is not None or solver != "legacy":
        from pace_ac.solvers import solve
        return solve(C, a, b, Ys, reg, reg_m, solver,
                     diagnostics if diagnostics is not None else {}, device)
    gamma = ot.unbalanced.sinkhorn_unbalanced(a, b, C, reg=reg, reg_m=reg_m)  # (N1,N2)
    rowsum = gamma.sum(axis=1, keepdims=True) + 1e-8
    out = (gamma @ Ys) / rowsum
    return out.astype(np.float32, copy=False)

def selective_uot_align(
    Z_query: np.ndarray,
    Z_bank: np.ndarray,
    U_or_P_attr: np.ndarray | None,
    reg: float = 0.1, reg_m: float = 1.0,
    downsample: int = 5, chunk: int | None = None,
    alpha: float = 1.0,
    alpha_gamma: float = 1.0,
    cost_mode: str = "legacy", solver="legacy", diagnostics=None, device="cpu"
) -> np.ndarray:
    """Inject the transport displacement projected onto the selected subspace."""
    Z_query = Z_query.astype(np.float32, copy=False)
    Z_bank  = Z_bank.astype(np.float32,  copy=False)


    if downsample > 1:
        q_idx = np.arange(0, len(Z_query), downsample)
        m_idx = np.arange(0, len(Z_bank),  downsample)
        Zq_ds, Zm_ds = Z_query[q_idx], Z_bank[m_idx]
        Ys_ds = Z_bank[m_idx]
    else:
        Zq_ds, Zm_ds, Ys_ds = Z_query, Z_bank, Z_bank


    Zq_attr = project(Zq_ds, U_or_P_attr)
    Zm_attr = project(Zm_ds, U_or_P_attr)


    Z_aligned_ds = uot_barycentric(Zq_attr, Zm_attr, Ys_ds, reg=reg, reg_m=reg_m, chunk=chunk, cost_mode=cost_mode,
                                  solver=solver, diagnostics=diagnostics, device=device)


    if len(Z_aligned_ds) != len(Z_query):
        import scipy.interpolate as si
        x_old = np.linspace(0.0, 1.0, len(Z_aligned_ds), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, len(Z_query),     dtype=np.float32)
        Z_interp = np.stack(
            [np.interp(x_new, x_old, Z_aligned_ds[:, d]) for d in range(Z_aligned_ds.shape[1])],
            axis=1
        ).astype(np.float32)
        Z_aligned = Z_interp
    else:
        Z_aligned = Z_aligned_ds


    if U_or_P_attr is not None:
        P = toP(U_or_P_attr)                       # (D,D)
        Zp_q  = (Z_query  @ P).astype(np.float32)
        Zp_al = (Z_aligned @ P).astype(np.float32)
        alpha_eff = float(alpha) ** float(alpha_gamma)
        Z_out = Z_query + alpha_eff * (Zp_al - Zp_q)
    else:

        Z_out = (1.0 - alpha) * Z_query + alpha * Z_aligned

    return Z_out.astype(np.float32, copy=False)
