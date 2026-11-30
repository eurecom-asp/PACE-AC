"""Run fixed6 operating points or the archived speaker-disjoint design."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pace_ac.assets import ROOT
from pace_ac.pipeline import checkpoints, model_env, defaults


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suite",
        choices=[
            "main",
            "ablation",
            "gamma_sweep",
            "speaker_disjoint",
            "solver_comparison",
        ],
    )
    p.add_argument("--data-root", type=Path, default=os.environ.get("PACE_DATA_ROOT"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--asset-dir", type=Path, default=ROOT / "assets")
    p.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--jobs", type=Path)
    p.add_argument(
        "--only", nargs="+", help="Select named operating points from the suite."
    )
    p.add_argument(
        "--max-jobs", type=int, default=0, help="Limit each arm for a smoke test."
    )
    p.add_argument(
        "--profile", choices=["historical-v4", "manuscript"], default="historical-v4"
    )
    p.add_argument(
        "--uot-solver", choices=["legacy", "log-domain"], default="log-domain"
    )
    p.add_argument("--metadata", type=Path)
    p.add_argument("--embedding-dir", type=Path)
    p.add_argument(
        "--transcript-dir",
        type=Path,
        help="Optional archived fold transcript JSONL directory.",
    )
    a = p.parse_args()
    if not a.data_root:
        p.error("Set PACE_DATA_ROOT or pass --data-root")
    import torch

    if torch.device(a.device).type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    out = a.output_dir or Path("outputs") / a.suite
    env = model_env(checkpoints(a.checkpoint_dir))
    env["PACE_CHECKPOINT_DIR"] = str(a.checkpoint_dir.resolve())

    def run(script, *args):
        subprocess.run(
            [sys.executable, str(ROOT / script), *map(str, args)], env=env, check=True
        )

    if a.suite == "speaker_disjoint":
        out.mkdir(parents=True, exist_ok=True)
        if a.metadata is None:
            a.metadata = out / "metadata.csv"
            run(
                "scripts/prepare_l2arctic.py",
                "--data-root",
                a.data_root,
                "--output",
                a.metadata,
            )
        if a.embedding_dir is None:
            a.embedding_dir = out / "embeddings"
            run(
                "scripts/extract_embeddings.py",
                "--metadata",
                a.metadata,
                "--wav_root",
                a.data_root,
                "--out_dir",
                a.embedding_dir,
                "--layer",
                6,
                "--frame-level",
                "--device",
                a.device,
            )
        run("reproduction/prepare_crossfit.py", "--metadata", a.metadata, "--out", out)
        for fold in range(4):
            run(
                "reproduction/run_crossfit.py",
                "--crossfit-dir",
                out,
                "--wav-root",
                a.data_root,
                "--emb-dir",
                a.embedding_dir,
                "--fold",
                fold,
                "--device",
                a.device,
                "--provenance",
                "--max-jobs",
                a.max_jobs,
                "--uot-solver",
                a.uot_solver,
            )
        if not a.max_jobs:
            run("reproduction/merge_crossfit.py", "--crossfit-dir", out)
            if a.transcript_dir is None:
                a.transcript_dir = out / "transcripts"
                run(
                    "reproduction/corpus_transcripts.py",
                    "--data-root",
                    a.data_root,
                    "--metadata",
                    a.metadata,
                    "--output-dir",
                    a.transcript_dir,
                )
            if a.transcript_dir:
                subprocess.run(
                    [
                        "bash",
                        str(ROOT / "reproduction/evaluate_crossfit.sh"),
                        *map(str, (out, a.metadata, a.data_root, a.transcript_dir)),
                    ],
                    env={**env, "PYTHON": sys.executable},
                    check=True,
                )
            run(
                "evaluation/crossfit/06_summarize_retrieval_provenance.py",
                "--crossfit-dir",
                out,
            )
        return
    c = defaults(a.profile)
    g = c["hard_blend_gamma"]
    al = c["alpha_n"]
    sp = c["retrieval_space"]
    jobs = a.jobs or ROOT / "protocols" / (
        "jobs_sweep.csv" if a.suite == "gamma_sweep" else "jobs_full.csv"
    )
    settings = []

    def add(name, mode, alpha, gamma, profile=a.profile, space=sp, solver=a.uot_solver):
        settings.append((name, mode, alpha, gamma, profile, space, solver))

    if a.suite == "solver_comparison":
        for solver in ("legacy", "log-domain"):
            add(solver, "full", al, g, solver=solver)
    if a.suite == "gamma_sweep":
        for gamma in (0.3, 0.5, 0.7):
            add("controlled_fusion_g" + str(gamma), "full", al, gamma)
    if a.suite in ("main", "ablation"):
        add("stage1_only", "no_knn", al, 0)
        add("controlled_fusion", "full", al, g)
        add("stage2_only", "no_uot", 0, g)
        add("reference_replacement", "full", al, 1.0)
        add(
            "manuscript_original_wavlm_retrieval",
            "full",
            1.0,
            g,
            profile="manuscript",
            space="full",
        )
        if a.suite == "ablation" and a.profile == "historical-v4":
            add("historical_full_space_stage1", "full_space_uot", 0.6, g)
    if a.only:
        missing = set(a.only) - {r[0] for r in settings}
        if missing:
            p.error("Unknown operating point(s): " + ", ".join(sorted(missing)))
        settings = [r for r in settings if r[0] in a.only]
    for name, mode, alpha, gamma, profile, space, solver in settings:
        run(
            "pace_ac/runner.py",
            "--profile",
            profile,
            "--uot-solver",
            solver,
            "--experiment",
            mode,
            "--jobs_csv",
            jobs,
            "--wav-root",
            a.data_root,
            "--bank_dir",
            a.asset_dir / "banks",
            "--U_nat",
            a.asset_dir / "subspaces/U_nat.npy",
            "--out_root",
            out / name,
            "--alpha_n",
            alpha,
            "--hard_blend_gamma",
            gamma,
            "--retrieval-space",
            space,
            "--device",
            a.device,
            "--max_jobs",
            a.max_jobs,
        )


if __name__ == "__main__":
    main()
