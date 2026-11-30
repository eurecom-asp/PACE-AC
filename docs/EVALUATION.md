# Evaluation

```bash
bash scripts/setup.sh --evaluation
source .venv/bin/activate
python scripts/download_models.py --evaluation
python evaluation/evaluate_all.py --manifest outputs/batch/converted_manifest.csv --output-dir outputs/evaluation --device cpu
python evaluation/aggregate_results.py --results-dir outputs/evaluation --output-dir outputs/tables
```

For fixed-protocol outputs use `--runs-root outputs/main` in place of the manifest. Optional `--arms` selects named variant directories. Give each evaluation a fresh output directory. Word and character error rates are computed per utterance against the source's Whisper-base transcription and averaged over scored pairs. STOI aligns source and converted recordings at 16 kHz by common length. Report ECAPA cosine and Resemblyzer cosine separately. Target probability is the classifier probability for the requested target. Per-pair seeds are derived from utterance and target identifiers.

`per_utterance_metrics.csv` joins metrics to conversion receipts. `overall_summary.csv` and `per_accent_summary.csv` give denominators, failure categories, runtime sums and the seven metrics. Numerical failures are a separate status from iteration-limit nonconvergence. `evaluation_config.json` and `model_provenance.json` identify inputs and evaluators. Runtime sums exclude model startup and include per-pair inference. Table export consumes completed evaluation summaries and writes CSV and LaTeX. Empty gamma tables indicate that no named gamma variant was scored.

Tables retain profile, solver and operating-point fields from the supplied run metadata. A missing measurement is shown as a dash in LaTeX. Named gamma variants are exported to their own table.

In the per-utterance CSV, use the variant, utterance identifier and target accent together as the pair key. Metric columns are `WER`, `CER`, `STOI`, `ECAPA_SIM`, `Resemblyzer_SIM`, `AccentAccuracy` and `TargetProb`. Rates are stored as fractions. Target accuracy measures classifier agreement with the requested accent. [Pinned evaluators](../configs/evaluation.yaml) · [Checkpoint manifest](../assets/manifest.json)
