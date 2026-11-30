"""Diagnostics and solvers for the POT 0.9.3 negative-entropy UOT objective."""

import sys
import warnings

import numpy as np
from scipy.special import logsumexp

TOL = 1e-6
MAX_ITER = 1000
EPS = 1e-8


class AlignmentFailure(RuntimeError):
    pass


def empty_diagnostics(solver, applicable=True):
    return dict(
        uot_solver=solver,
        uot_status="UOT_NOT_ATTEMPTED" if applicable else "UOT_NOT_APPLICABLE",
        uot_converged=None,
        uot_iterations=None,
        uot_final_error=None,
        uot_warning=[],
        uot_total_mass=None,
        uot_zero_mass_rows=None,
        uot_low_mass_rows=None,
        uot_min_row_mass=None,
        uot_median_row_mass=None,
        uot_rows=None,
        kernel_zero_fraction=None,
        mean_stage1_shift_norm=None,
        generation_success=False,
    )


def _mass_stats(log_mass, d):
    # A finite log mass can represent a legitimate mass below the float64 range.
    log_mass = np.asarray(log_mass, dtype=np.float64)
    d.update(
        uot_rows=len(log_mass),
        uot_total_mass=float(np.exp(logsumexp(log_mass))),
        uot_zero_mass_rows=int(np.isneginf(log_mass).sum()),
        uot_low_mass_rows=int((log_mass < np.log(EPS)).sum()),
        uot_min_row_mass=float(np.exp(log_mass.min())),
        uot_median_row_mass=float(np.median(np.exp(log_mass))),
        uot_min_log_row_mass=float(log_mass.min())
        if np.isfinite(log_mass.min())
        else None,
    )


def _log_domain(C, a, b, values, reg, reg_m, device):
    """Alternate exact log reductions, blocking columns to bound temporary storage."""
    import torch

    dev = torch.device(device)
    n, m = C.shape

    # Keep the original float32 cost on host. Store the log-kernel once when it fits.
    def tensor(x):
        return torch.as_tensor(x, device=dev, dtype=torch.float64)

    width = max(1, min(m, 4000000 // n))
    slices = [slice(j, min(j + width, m)) for j in range(0, m, width)]
    retain = n * m <= 35000000

    def kernel(s):
        return tensor(C[:, s]) / -reg

    blocks = [kernel(s) for s in slices] if retain else None

    def pieces():
        for i, s in enumerate(slices):
            yield s, blocks[i] if retain else kernel(s)

    la, lb = tensor(np.log(a.astype("d"))), tensor(np.log(b.astype("d")))
    u, v = torch.zeros_like(la), torch.zeros_like(lb)
    tau = reg_m / (reg_m + reg)

    def rows(v):
        acc = torch.full_like(u, -torch.inf)
        for s, k in pieces():
            acc = torch.logaddexp(acc, torch.logsumexp(k + v[s], dim=1))
        return acc

    for it in range(1, MAX_ITER + 1):
        un = tau * (la - rows(v))
        vn = torch.cat(
            [
                tau * (lb[s] - torch.logsumexp(k + un[:, None], dim=0))
                for s, k in pieces()
            ]
        )
        error = float(torch.maximum((u - un).abs().max(), (v - vn).abs().max()))
        u, v = un, vn
        if not np.isfinite(error) or error <= TOL:
            break
    ln = rows(v)
    lm = u + ln
    # exp(log plan - log(row mass + epsilon)) retains the historical damping.
    # Center first, then apply the bounded log-mass gate (no float32 dense plan).
    gate = torch.sigmoid(lm - np.log(EPS))
    out = torch.zeros((n, values.shape[1]), dtype=torch.float64, device=dev)
    for s, k in pieces():
        w = (k + v[s] - ln[:, None]).exp()
        out.addmm_(w, tensor(values[s]))
    return (out * gate[:, None]).cpu().numpy(), lm.cpu().numpy(), it, error


def _pot(C, a, b, reg, reg_m, solver):
    import ot

    # POT logs stabilized residuals only at selected iterations and omits cpt.
    # Read its actual loop counter at return, without replacing any operations.
    count = {}
    target = (
        ot.unbalanced.sinkhorn_stabilized_unbalanced.__code__
        if solver == "stabilized"
        else None
    )
    previous = sys.getprofile()

    def counter(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event == "return" and frame.f_code is target:
            count["iterations"] = int(frame.f_locals["cpt"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if target is not None:
                sys.setprofile(counter)
            plan, log = ot.unbalanced.sinkhorn_unbalanced(
                a,
                b,
                C,
                reg,
                reg_m,
                method="sinkhorn_stabilized" if target else "sinkhorn",
                reg_type="entropy",
                numItermax=MAX_ITER,
                stopThr=TOL,
                log=True,
            )
        finally:
            if target is not None:
                sys.setprofile(previous)
    messages = [str(w.message) for w in caught]
    for w in caught:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    errors = log["err"]
    return (
        plan,
        messages,
        count.get("iterations", len(errors)),
        float(errors[-1]) if errors else None,
    )


def solve(C, a, b, values, reg, reg_m, solver, d, device="cpu"):
    if solver not in ("legacy", "stabilized", "log-domain"):
        raise ValueError("Unknown UOT solver")
    if not (reg > 0 and reg_m > 0 and np.isfinite([reg, reg_m]).all()):
        raise ValueError("reg and reg_m must be finite and positive")
    if not np.isfinite(C).all() or not np.isfinite(values).all():
        d.update(uot_status="UOT_NUMERICAL_FAILURE", uot_converged=False)
        raise AlignmentFailure("non-finite cost or synthesis features")
    legacy = solver == "legacy"
    dtype = np.float32 if legacy else np.float64
    zeros = 0
    for j in range(0, C.shape[1], 4096):
        zeros += np.count_nonzero(np.exp(-C[:, j : j + 4096].astype(dtype) / reg) == 0)
    d["kernel_zero_fraction"] = zeros / C.size
    if solver == "log-domain":
        out, lm, it, error = _log_domain(C, a, b, values, reg, reg_m, device)
        msgs = []
        finite = np.isfinite(lm).all() and np.isfinite(out).all()
        if finite:
            _mass_stats(lm, d)
    else:
        plan, msgs, it, error = _pot(
            C.astype(dtype, copy=False),
            a.astype(dtype, copy=False),
            b.astype(dtype, copy=False),
            reg,
            reg_m,
            solver,
        )
        finite = np.isfinite(plan).all() and (plan >= 0).all()
        if finite:
            mass = plan.sum(axis=1, keepdims=True)
            with np.errstate(divide="ignore"):
                _mass_stats(np.log(mass.astype("d").ravel()), d)
            out = (plan @ values) / (mass + EPS)
            finite = np.isfinite(out).all()
    numerical = not finite or any(
        "Numerical errors at iteration" in m or "overflow" in m or "invalid value" in m
        for m in msgs
    )
    converged = bool(
        not numerical
        and error is not None
        and np.isfinite(error)
        and error <= TOL
        and not any("did not converge" in m for m in msgs)
    )
    status = (
        "UOT_CONVERGED"
        if converged
        else ("UOT_NUMERICAL_FAILURE" if numerical else "UOT_NOT_CONVERGED")
    )
    d.update(
        uot_status=status,
        uot_converged=converged,
        uot_iterations=it,
        uot_final_error=error if error is not None and np.isfinite(error) else None,
        uot_warning=msgs,
    )
    if not finite or (not legacy and not converged):
        raise AlignmentFailure(f"{solver}: {status} (iterations={it}, error={error})")
    return out.astype(np.float32, copy=False)
