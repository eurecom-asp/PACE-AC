import warnings
import numpy as np
import pytest
import ot
from pace_ac.solvers import AlignmentFailure, empty_diagnostics, solve
from pace_ac.transport import selective_uot_align


def problem(cost, solver, vals=None):
    C = np.asarray(cost, dtype="f")
    a = np.full(len(C), 1 / len(C), dtype="f")
    b = np.full(C.shape[1], 1 / C.shape[1], dtype="f")
    d = empty_diagnostics(solver)
    y = solve(
        C,
        a,
        b,
        np.eye(len(b), dtype="f") if vals is None else vals,
        0.01,
        0.1,
        solver,
        d,
    )
    return y, d


@pytest.mark.parametrize("solver", ["legacy", "stabilized", "log-domain"])
def test_same_entropy_objective(solver):
    C = np.array([[0.014, 0.009, 0.025], [0.008, 0.019, 0.016]], "f")
    a = np.full(2, 0.5, "f")
    b = np.full(3, 1 / 3, "f")
    g = ot.unbalanced.sinkhorn_unbalanced(
        a.astype("d"),
        b.astype("d"),
        C.astype("d"),
        0.01,
        0.1,
        reg_type="entropy",
        stopThr=1e-12,
    )
    y, d = problem(C, solver)
    np.testing.assert_allclose(y, g / (g.sum(1)[:, None] + 1e-8), rtol=2e-5, atol=1e-6)
    assert (
        d["uot_converged"] and d["uot_iterations"] > 0 and d["uot_final_error"] <= 1e-6
    )
    assert d["uot_total_mass"] == pytest.approx(g.sum(), rel=1e-5)


def test_warning_and_empty_rows_legacy():
    with pytest.warns(UserWarning, match="Numerical errors"):
        y, d = problem([[20.0, 20.0], [0.01, 0.02]], "legacy")
    assert (
        d["uot_zero_mass_rows"] == 1
        and d["uot_iterations"] == 0
        and not d["uot_converged"]
    )
    assert d["uot_status"] == "UOT_NUMERICAL_FAILURE" and np.all(y[0] == 0)


def test_stabilized_rejects_failure():
    with pytest.raises(AlignmentFailure), pytest.warns(UserWarning):
        problem([[100.0, 110.0], [120.0, 130.0]], "stabilized")


def test_log_domain_underflow_and_legitimate_small_mass():
    y, d = problem([[8.0]], "log-domain")
    # scalar optimum x = exp(-C/(epsilon+2*rho)) for unit marginals
    mass = np.exp(-8 / 0.21)
    assert d["kernel_zero_fraction"] == 1 and d["uot_low_mass_rows"] == 1
    assert d["uot_zero_mass_rows"] == 0 and d["uot_converged"]
    assert d["uot_total_mass"] == pytest.approx(mass, rel=2e-5, abs=0)
    assert y.item() == pytest.approx(mass / (mass + 1e-8), rel=2e-5, abs=0)


def test_reject_nonfinite_plan(monkeypatch):
    def bad(*args, **kwargs):
        return np.array([[np.nan]]), {"err": [0.0]}

    monkeypatch.setattr(ot.unbalanced, "sinkhorn_unbalanced", bad)
    with pytest.raises(AlignmentFailure):
        problem([[0.01]], "legacy")


@pytest.mark.parametrize("alpha", [0.0, 0.4])
def test_subspace_invariants(alpha):
    q = np.array([[0.1, 4.0], [0.2, 9.0]], "f")
    b = q + 1
    y = selective_uot_align(
        q,
        b,
        np.array([[1.0], [0.0]], "f"),
        alpha=alpha,
        downsample=1,
        solver="log-domain",
    )
    np.testing.assert_array_equal(y[:, 1], q[:, 1])
    if alpha == 0:
        np.testing.assert_array_equal(y, q)
    else:
        assert (np.abs(y[:, 0] - q[:, 0]) > 0.0001).any()


def test_legacy_regression():
    q = np.array([[0.15, 0.24], [0.18, 0.25]], "f")
    b = q + 0.02
    expected = selective_uot_align(q, b, None, downsample=1)
    d = empty_diagnostics("legacy")
    actual = selective_uot_align(q, b, None, downsample=1, diagnostics=d)
    np.testing.assert_array_equal(actual, expected)


def test_not_applicable():
    d = empty_diagnostics("legacy", False)
    assert d["uot_converged"] is None and d["uot_status"] == "UOT_NOT_APPLICABLE"


@pytest.mark.parametrize(
    "solver,policy,generated,expected_shift",
    [
        ("legacy", None, True, "positive"),
        ("legacy", "error", False, None),
        ("stabilized", None, False, None),
        ("stabilized", "no-edit", True, "zero"),
    ],
)
def test_runner_failure_policy(
    tmp_path, monkeypatch, solver, policy, generated, expected_shift
):
    import json
    import sys
    from types import SimpleNamespace
    import torch
    from pace_ac import runner as app

    manifest = tmp_path / "jobs.csv"
    manifest.write_text(
        "src_wav,tgt_acc,src_acc,utt_id\nsource.wav,chinese,arabic,utt\n"
    )
    basis = tmp_path / "basis.npy"
    np.save(basis, np.eye(1024, 1, dtype="f"))
    output = tmp_path / "out"
    argv = [
        "pace_ac/runner.py",
        "--profile",
        "historical-v4",
        "--experiment",
        "no_knn",
        "--jobs_csv",
        str(manifest),
        "--out_root",
        str(output),
        "--bank_dir",
        str(tmp_path),
        "--U_nat",
        str(basis),
        "--device",
        "cpu",
        "--uot-solver",
        solver,
    ]
    if policy:
        argv += ["--uot-failure-policy", policy]
    monkeypatch.setattr(sys, "argv", argv)
    z = torch.ones((2, 1024))
    monkeypatch.setattr(app, "build_wavlm", lambda *a: None)
    monkeypatch.setattr(
        app,
        "build_hifigan",
        lambda *a: (lambda z: z, SimpleNamespace(sampling_rate=16000)),
    )
    monkeypatch.setattr(
        app, "KNeighborsVC", lambda **kw: SimpleNamespace(get_features=lambda path: z)
    )
    monkeypatch.setattr(
        app.torchaudio,
        "info",
        lambda path: SimpleNamespace(num_frames=640, sample_rate=16000),
    )
    monkeypatch.setattr(app, "load_bank", lambda *a: z.numpy())
    monkeypatch.setattr(app, "_save_with_limiter", lambda y, sr, path: path.touch())

    def numerical_failure(z, bank, basis, args, diag, device):
        diag.update(uot_converged=False, uot_status="UOT_NUMERICAL_FAILURE")
        if solver == "legacy":
            return z + 0.1
        raise AlignmentFailure("invalid plan")

    monkeypatch.setattr(app, "maybe_uot", numerical_failure)
    if generated:
        app.main()
    else:
        with pytest.raises(SystemExit):
            app.main()
    d = json.loads((output / "conversions.jsonl").read_text())
    assert d["generation_success"] == generated
    assert d["uot_converged"] is False and d["uot_status"] == "UOT_NUMERICAL_FAILURE"
    if expected_shift == "positive":
        assert d["mean_stage1_shift_norm"] > 0
    if expected_shift == "zero":
        assert d["mean_stage1_shift_norm"] == 0 and d["used_no_edit_fallback"]
    assert json.loads((output / "run_meta.json").read_text())["failed"] == int(
        not generated
    )
