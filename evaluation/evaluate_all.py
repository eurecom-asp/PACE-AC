"""Evaluate conversions with the pinned frozen evaluators and export tables."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pace_ac.assets import ROOT, registry, digest, valid
from evaluation.reporting import read_jsonl, render


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="converted_manifest.csv")
    source.add_argument(
        "--runs-root",
        type=Path,
        help="Named subdirectories containing conversions.jsonl",
    )
    p.add_argument("--arms", nargs="+")
    p.add_argument("--name", default="converted")
    p.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []
    configs = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        if a.manifest:
            runs = Path(tmp)
            arms = [a.name]
            if Path(a.name).name != a.name or a.name in (".", ".."):
                raise ValueError("Invalid variant name")
            arm = runs / a.name
            arm.mkdir()
            receipt = a.manifest.parent / "provenance.json"
            if receipt.is_file():
                configs[a.name] = json.loads(receipt.read_text()).get("config", {})
            with a.manifest.open() as f:
                for r in csv.DictReader(f):
                    r["generation_success"] = r["generation_success"].lower() == "true"
                    r["uot_converged"] = {"true": True, "false": False, "": None}[
                        r["uot_converged"].lower()
                    ]
                    for k in ("src_wav", "output"):
                        r[k] = str((a.manifest.resolve().parent / r[k]).resolve())
                    if (
                        r["generation_success"]
                        and r.get("wav_sha256")
                        and digest(Path(r["output"])) != r["wav_sha256"]
                    ):
                        raise ValueError(f"Converted WAV changed: {r['output']}")
                    records.append({**r, "variant": a.name})
            (arm / "conversions.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records)
            )
        else:
            runs = a.runs_root.resolve()
            arms = a.arms or sorted(
                d.name for d in runs.iterdir() if (d / "conversions.jsonl").is_file()
            )
            for arm in arms:
                meta = runs / arm / "run_meta.json"
                if meta.is_file():
                    configs[arm] = json.loads(meta.read_text())
                records.extend(
                    {**r, "variant": arm}
                    for r in read_jsonl(runs / arm / "conversions.jsonl")
                )
        assets = [r for r in registry() if r["role"] == "evaluation"]
        from pace_ac.assets import obtain

        for r in assets:
            obtain(r, a.checkpoint_dir, offline=True)

        def model(group):
            row = next(r for r in assets if r["path"].startswith(group + "/"))
            path = a.checkpoint_dir.resolve() / row["path"]
            return path if group == "whisper" else path.parent

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "evaluation/evaluate_diagnostic.py"),
                "--runs-root",
                str(runs),
                "--arms",
                *arms,
                "--whisper-checkpoint",
                str(model("whisper")),
                "--ecapa-snapshot",
                str(model("ecapa")),
                "--accent-snapshot",
                str(model("accent")),
                "--device",
                a.device,
                "--out-dir",
                str(out / "raw"),
            ],
            check=True,
        )
    render(records, read_jsonl(out / "raw/metrics.jsonl"), out, configs)
    (out / "evaluation_config.json").write_text(
        json.dumps(
            {
                "reference": "Whisper-base English transcript of source",
                "aggregation": "macro per pair",
                "arms": arms,
                "conversion_configs": configs,
                "device": a.device,
                "config": yaml.safe_load(
                    (ROOT / "configs/evaluation.yaml").read_text()
                ),
            },
            indent=2,
        )
    )
    (out / "model_provenance.json").write_text(
        json.dumps(
            {
                "models": assets,
                "runtime": json.loads((out / "raw/evaluators.json").read_text()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
