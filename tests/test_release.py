import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import torchaudio

from pace_ac import assets, pipeline as pipe
from evaluation.reporting import render


@pytest.mark.parametrize(
    "profile,gain,stride", [("historical-v4", 0.4, 5), ("manuscript", 1.0, 1)]
)
def test_profiles(profile, gain, stride):
    c = pipe.defaults(profile)
    assert (c["alpha_n"], c["downsample"], c["match_stride"], c["basis_rank"]) == (
        gain,
        stride,
        stride,
        4,
    )
    assert pipe.defaults()["profile"] == "historical-v4"
    assert c["uot_solver"] == "log-domain"


@pytest.mark.parametrize(
    "script",
    [
        "scripts/convert.py",
        "scripts/convert_batch.py",
        "scripts/download_models.py",
        "scripts/rebuild_assets.py",
        "evaluation/evaluate_all.py",
        "reproduction/protocol.py",
    ],
)
def test_help_from_another_directory(tmp_path, script):
    subprocess.run(
        [sys.executable, str(assets.ROOT / script), "--help"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )


def test_manifest_and_alias(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text("utt_id,input_wav,target_accent\na,wavs/a.wav,MaNdArIn\n")
    assert pipe.manifest(p) == [("a", tmp_path / "wavs/a.wav", "chinese")]
    with pytest.raises(ValueError, match="Unknown target accent"):
        assets.canonical("French")


def test_checksum_and_offline(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"good")
    r = dict(
        group="checkpoint",
        path="test/file",
        url=source.as_uri(),
        size=4,
        sha256=assets.digest(source),
    )
    p = assets.obtain(r, tmp_path)
    assert assets.obtain(r, tmp_path, offline=True) == p
    p.write_bytes(b"evil")
    with pytest.raises(ValueError, match="incorrect checkpoint"):
        assets.obtain(r, tmp_path, offline=True)
    assert assets.obtain(r, tmp_path).read_bytes() == b"good"


def test_checkpoint_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="WavLM"):
        pipe.checkpoints(tmp_path)


def test_missing_bank(tmp_path, monkeypatch):
    (tmp_path / "subspaces").mkdir()
    (tmp_path / "subspaces/U_nat.npy").write_bytes(b"basis")
    monkeypatch.setattr(pipe, "checkpoints", lambda _: {})
    with pytest.raises(FileNotFoundError, match="bank_nat_korean"):
        pipe.convert(
            [("a", tmp_path / "input.wav", "korean")],
            tmp_path / "out",
            tmp_path,
            tmp_path,
            pipe.defaults(),
        )


def test_resume_verifies_config_input_bank_and_output(tmp_path, monkeypatch):
    (tmp_path / "subspaces").mkdir()
    (tmp_path / "subspaces/U_nat.npy").write_bytes(b"basis")
    (tmp_path / "banks").mkdir()
    bank = tmp_path / "banks/bank_nat_korean.npy"
    bank.write_bytes(b"bank")
    source = tmp_path / "src.wav"
    source.write_bytes(b"src")
    weights = {name: source for name in ("WavLM-Large.pt", "prematch_g_02500000.pt")}
    monkeypatch.setattr(pipe, "checkpoints", lambda _: weights)
    calls = []

    def runner(args, env):
        calls.append(args)
        root = Path(args[args.index("--out_root") + 1])
        out = root / "out.wav"
        out.write_bytes(b"audio")
        row = dict(
            utt_id="a",
            tgt_acc="korean",
            output=str(out),
            src_wav=str(source),
            generation_success=True,
        )
        (root / "conversions.jsonl").write_text(json.dumps(row) + "\n")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(pipe.subprocess, "run", runner)
    rows = [("a", source, "korean")]
    out = tmp_path / "run"
    c = pipe.defaults()
    args = (rows, out, tmp_path, tmp_path)
    records = pipe.convert(*args, c)
    assert (out / "provenance.json").is_file() and (
        out / "converted_manifest.csv"
    ).is_file()
    pipe.convert(*args, c, resume=True)
    assert len(calls) == 1
    Path(records[0]["output"]).write_bytes(b"changed")
    pipe.convert(*args, c, resume=True)
    assert len(calls) == 2
    with pytest.raises(ValueError, match="hashes changed"):
        pipe.convert(*args, {**c, "alpha_n": 0.3}, resume=True)
    bank.write_bytes(b"other")
    with pytest.raises(ValueError, match="hashes changed"):
        pipe.convert(*args, c, resume=True)


def test_resample_stereo(tmp_path):
    from scripts.extract_embeddings import load_wav_any

    path = tmp_path / "test.wav"
    torchaudio.save(
        str(path), torch.stack([torch.zeros(8000), torch.ones(8000) * 0.5]), 8000
    )
    x, sr = load_wav_any(path, 16000)
    assert x.shape == (1, 16000) and sr == 16000 and abs(x.mean().item() - 0.25) < 0.001


def test_missing_custom_refs(tmp_path):
    with pytest.raises(ValueError, match="No reference"):
        pipe.references(tmp_path, tmp_path / "bank", tmp_path, "cpu")


def test_report_keeps_failed_denominator(tmp_path):
    rows = [
        dict(
            variant="x",
            utt_id="a",
            tgt_acc="korean",
            generation_success=False,
            uot_converged=False,
            uot_status="UOT_NUMERICAL_FAILURE",
        )
    ]
    render(rows, [], tmp_path)
    with (tmp_path / "overall_summary.csv").open() as f:
        r = next(csv.DictReader(f))
    assert (
        r["n_total"],
        r["n_scored"],
        r["n_failed"],
        r["n_uot_numerical_failure"],
        r["WER"],
    ) == ("1", "0", "1", "1", "")
    with pytest.raises(ValueError, match="Mismatch"):
        render([{**rows[0], "generation_success": True}], [], tmp_path)


def test_configuration_matches_solver_constants():
    from pace_ac.solvers import TOL, MAX_ITER, EPS

    config = pipe.defaults()
    assert (
        config["max_iterations"],
        config["stop_threshold"],
        config["barycenter_epsilon"],
    ) == (MAX_ITER, TOL, EPS)


def test_interrupted_receipt_ignores_only_incomplete_tail(tmp_path):
    p = tmp_path / "interrupted.jsonl"
    p.write_text('{"complete":true}\n{"midway"')
    assert pipe.read_records(p) == [{"complete": True}]
    p.write_text('{"broken":}\n')
    with pytest.raises(json.JSONDecodeError):
        pipe.read_records(p)
