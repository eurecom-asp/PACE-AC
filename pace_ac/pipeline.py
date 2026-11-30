"""Portable inference entry points backed by the validated RC2 runner."""

import argparse
import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import yaml
from pathlib import Path
from .assets import ROOT, canonical, digest, registry, require_file, valid


def defaults(profile=None):
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    name = profile or config["profile"]
    values = json.loads((ROOT / config["profile_directory"] / (name + ".json")).read_text())
    return {**config, **values}


def options(p):
    p.add_argument("--asset-dir", type=Path, default=ROOT / "assets")
    p.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--profile", choices=["historical-v4", "manuscript"])
    p.add_argument("--uot-solver", choices=["legacy", "log-domain", "stabilized"])
    p.add_argument(
        "--device", help="cpu, cuda or cuda:N (automatically selected by default)"
    )
    p.add_argument("--alpha", type=float)
    p.add_argument("--gamma", type=float)
    p.add_argument("--topk", type=int)


def resolved(a):
    config = defaults(a.profile)
    for k, v in [
        ("alpha_n", a.alpha),
        ("hard_blend_gamma", a.gamma),
        ("topk", a.topk),
        ("uot_solver", a.uot_solver),
        ("device", a.device),
    ]:
        if v is not None:
            config[k] = v
    import torch

    if config["device"] == "auto":
        config["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(config["device"])
    if (
        device.type not in ("cpu", "cuda")
        or device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise ValueError(f"Device unavailable: {device}")
    if not (
        0 <= config["hard_blend_gamma"] <= 1
        and 0 <= config["alpha_n"] <= 1
        and config["topk"] > 0
    ):
        raise ValueError("Alpha and gamma must be in [0,1] and topk must be positive.")
    return config


def checkpoints(directory):
    found = {}
    for r in registry():
        if r["group"] == "checkpoint" and r["role"] == "inference":
            p = require_file(directory.resolve() / r["path"])
            if not valid(p, r):
                raise ValueError(f"Checkpoint checksum mismatch: {p}")
            found[r["path"]] = p
    return found


def model_env(weights):
    return {
        **os.environ,
        "PACE_WAVLM_CKPT": str(weights["WavLM-Large.pt"]),
        "PACE_HIFIGAN_CKPT": str(weights["prematch_g_02500000.pt"]),
    }


def save_csv(path, rows, keys):
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)


def manifest(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return [
        (
            r["utt_id"],
            (path.parent / r["input_wav"]).resolve(),
            canonical(r["target_accent"]),
        )
        for r in rows
    ]


def read_records(path):
    if not path.exists():
        return []
    rows = []
    with path.open() as stream:
        for line in stream:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
                # A killed writer can leave the final line incomplete.
    return rows


def convert(rows, directory, assets, models, config, resume=False, bank_dir=None):
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _locked(
            rows, directory, assets.resolve(), models, config, resume, bank_dir
        )


def _locked(rows, out, assets, models, c, resume, bank_dir):
    keys = [(i, t) for i, _, t in rows]
    if len(set(keys)) != len(keys) or any(
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", i) for i, _ in keys
    ):
        raise ValueError(
            "Use unique utterance/target pairs and portable utterance IDs."
        )
    weights = checkpoints(models)
    basis = require_file(assets / "subspaces/U_nat.npy")
    bank_dir = bank_dir or assets / "banks"
    files = {"basis": basis, "vocoder_config": ROOT / "hifigan/config_v1_wavlm.json"}
    for label in sorted({t for _, t in keys}):
        files["bank_" + label] = require_file(bank_dir / f"bank_nat_{label}.npy")
    fingerprints = {r["path"]: r["sha256"] for r in registry() if r["path"] in weights}
    fingerprints.update({k: digest(v) for k, v in files.items()})
    signature = {
        "config": c,
        "assets": fingerprints,
        "inputs": [
            [i, str(p), t, digest(p) if p.is_file() else None] for i, p, t in rows
        ],
        "implementation": {
            p.name: digest(p)
            for p in (
                ROOT / "run_pace_ac.py",
                ROOT / "uot_solvers.py",
                ROOT / "matcher.py",
                ROOT / "uot_utils.py",
                ROOT / "knnvc_utils.py",
                ROOT / "convert_with_vocoder.py",
                ROOT / "wavlm/WavLM.py",
                ROOT / "wavlm/modules.py",
                ROOT / "hifigan/models.py",
            )
        },
    }
    receipt = out / "provenance.json"
    if receipt.exists():
        if not resume:
            raise FileExistsError(
                f"Output already exists. Use --resume or choose a fresh directory: {out}"
            )
        if json.loads(receipt.read_text()) != signature:
            raise ValueError(
                "Configuration, implementation, input or asset hashes changed. Use a new output directory."
            )
    else:
        tmp = out / "provenance.tmp"
        tmp.write_text(json.dumps(signature, indent=2))
        tmp.replace(receipt)
    records = {}
    log = out / "receipts.jsonl"
    previous = []
    for attempt in sorted(out.glob("attempt-*/conversions.jsonl")):
        previous.extend(read_records(attempt))
    previous.extend(read_records(log))
    for r in previous:
        key = (r["utt_id"], r["tgt_acc"])
        path = Path(r["output"])
        if (
            key not in records
            and r["generation_success"]
            and r.get("wav_sha256")
            and path.is_file()
            and digest(path) == r["wav_sha256"]
        ):
            records[key] = r
    todo = [r for r in rows if (r[0], r[2]) not in records]
    if todo:
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=out))
        jobs = attempt / "jobs.csv"
        save_csv(
            jobs,
            [dict(utt_id=i, src_wav=str(p), tgt_acc=t) for i, p, t in todo],
            ["utt_id", "src_wav", "tgt_acc"],
        )
        args = [
            "--hash-outputs",
            "--profile",
            c["profile"],
            "--uot-solver",
            c["uot_solver"],
            "--experiment",
            "full",
            "--jobs_csv",
            jobs,
            "--bank_dir",
            bank_dir,
            "--U_nat",
            basis,
            "--hifigan_ckpt",
            weights["prematch_g_02500000.pt"],
            "--out_root",
            attempt,
            "--device",
            c["device"],
            "--log_every",
            1,
        ]
        for field in (
            "reg",
            "reg_m",
            "downsample",
            "match_stride",
            "topk",
            "alpha_n",
            "hard_blend_gamma",
        ):
            args.extend(["--" + field, c[field]])
        result = subprocess.run(
            [sys.executable, str(ROOT / "run_pace_ac.py"), *map(str, args)],
            env=model_env(weights),
        )
        with log.open("a", buffering=1) as stream:
            for r in read_records(attempt / "conversions.jsonl"):
                if r["generation_success"] and not r.get("wav_sha256"):
                    r["wav_sha256"] = digest(Path(r["output"]))
                stream.write(json.dumps(r, allow_nan=False) + "\n")
                records[r["utt_id"], r["tgt_acc"]] = r
        if result.returncode and not (attempt / "conversions.jsonl").exists():
            result.check_returncode()
    ordered = [records[k] for k in keys if k in records]
    fields = [
        "utt_id",
        "src_wav",
        "tgt_acc",
        "output",
        "generation_success",
        "generation_status",
        "error",
        "uot_solver",
        "uot_status",
        "uot_converged",
        "runtime_s",
        "wav_sha256",
    ]
    save_csv(out / "converted_manifest.csv", ordered, fields)
    if len(ordered) != len(rows) or not all(r["generation_success"] for r in ordered):
        raise RuntimeError(
            f"Incomplete conversion. See {out/'converted_manifest.csv'} and attempt diagnostics."
        )
    return ordered


def references(directory, work, models, device):
    wavs = sorted(
        p.resolve()
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in (".wav", ".flac")
    )
    if not wavs:
        raise ValueError(f"No reference WAV or FLAC found in {directory}")
    work.mkdir(parents=True, exist_ok=False)
    metadata = work / "references.csv"
    save_csv(
        metadata, [dict(path=p, accent="reference") for p in wavs], ["path", "accent"]
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "build_banks.py"),
            "--strict",
            "--metadata",
            str(metadata),
            "--wav_root",
            str(directory.resolve()),
            "--out_dir",
            str(work),
            "--device",
            device,
        ],
        env=model_env(checkpoints(models)),
        check=True,
    )
    require_file(work / "bank_nat_reference.npy")
    return work


def single(argv=None):
    p = argparse.ArgumentParser(
        description="Convert one utterance with frozen PACE-AC."
    )
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--target-accent", type=canonical)
    group.add_argument("--reference-dir", type=Path)
    options(p)
    a = p.parse_args(argv)
    c = resolved(a)
    work = Path(str(a.output.resolve()) + ".pace-ac")
    if a.output.exists() or work.exists():
        raise FileExistsError(f"Choose a new output: {a.output}")
    bank = None
    if a.reference_dir:
        require_file(a.asset_dir / "subspaces/U_nat.npy")
        bank = references(
            a.reference_dir, work / "reference-bank", a.checkpoint_dir, c["device"]
        )
    row = convert(
        [("source", a.input.resolve(), a.target_accent or "reference")],
        work,
        a.asset_dir,
        a.checkpoint_dir,
        c,
        bank_dir=bank,
    )[0]
    with (
        tempfile.NamedTemporaryFile(dir=a.output.parent, delete=False) as dst,
        open(row["output"], "rb") as src,
    ):
        shutil.copyfileobj(src, dst)
    Path(dst.name).replace(a.output)
    print(
        f"{a.output}: {row['runtime_s']:.3f}s, {row['uot_status']}. Provenance: {work}"
    )


def batch(argv=None):
    p = argparse.ArgumentParser(
        description="Convert a manifest, reusing models and target banks."
    )
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", "--skip-existing", action="store_true")
    options(p)
    a = p.parse_args(argv)
    rows = convert(
        manifest(a.manifest),
        a.output_dir,
        a.asset_dir,
        a.checkpoint_dir,
        resolved(a),
        a.resume,
    )
    print(f"Verified {len(rows)} converted utterances in {a.output_dir}")
