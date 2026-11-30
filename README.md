# PACE-AC: Partial Accent-Control Editing in Frozen Speech Representations for Accent Conversion

Yangyang Qu, Michele Panariello, Massimiliano Todisco and Nicholas Evans · EURECOM · IEEE SLT 2026. [Paper](https://arxiv.org/abs/2609.22031) · [EURECOM record](https://www.eurecom.fr/en/publication/8985)

PACE-AC edits a frozen WavLM frame sequence in an accent-predictive subspace. Unbalanced optimal transport (UOT) supplies a source edit. Nearest-neighbor frames from non-parallel target-accent references supply a second signal. Controlled fusion combines the two before a frozen HiFi-GAN synthesizes the waveform. The method requires no accent-conditioned generator training. The implementation supports CPU and CUDA, a stable log-domain solver, batch conversion and matched objective evaluation.

## Quick start

Use Linux x86_64 and Python 3.10. The example uses audio and an unpacked L2-ARCTIC corpus you have permission to process. No sample recording is bundled. Obtain L2-ARCTIC through its [official corpus page](https://psi.engr.tamu.edu/l2-arctic-corpus/).

```bash
git clone https://github.com/eurecom-asp/PACE-AC.git
cd PACE-AC
bash scripts/setup.sh
source .venv/bin/activate
python scripts/download_models.py --inference-only
```

A fresh checkout needs a rank-four basis and six reference banks. The public route builds them locally. Choose a device available on your machine, and point the data root at the directory containing `ABA/wav` and the other speakers.

```bash
export PACE_DATA_ROOT=/path/to/L2-ARCTIC
python scripts/rebuild_assets.py --data-root "$PACE_DATA_ROOT" --device cpu
bash scripts/run_demo.sh /path/to/source.wav outputs/demo.wav
```

If you already hold an authorized copy of the historical asset archive, import it in place of the rebuild step. There is no public URL for that archive.

```bash
python scripts/download_assets.py --archive /path/to/PACE-AC-INFERENCE-ASSETS.tar.gz
```

The demo prints conversion time and UOT status. The adjacent `.pace-ac` directory contains the configuration, hashes and per-utterance diagnostics. A corpus-wide rebuild can require substantial CPU RAM and disk space. The data guide includes a tested 24-recording alternative for a first functional conversion. See [installation](docs/INSTALLATION.md), [model inventory](docs/MODEL_ASSETS.md) and [data preparation](docs/DATA_PREPARATION.md).

## Convert your own audio

```bash
python scripts/convert.py --input source.wav --target-accent korean --output converted.wav
pace-ac convert --input source.wav --target-accent spanish --gamma 0.3 --output gamma03.wav
```

Choose `arabic`, `chinese`, `hindi`, `korean`, `spanish` or `vietnamese`. `Mandarin` is an alias for `chinese`. Audio is mixed to mono and resampled to 16 kHz. Use `--device cpu` or `--device cuda:0` to select the backend. Use `--asset-dir` and `--checkpoint-dir` for alternative storage locations.

Alpha controls the Stage 1 projected edit. Gamma controls the contribution of retrieved frames in Stage 2. Try gamma 0.3, 0.7 and 1.0 with distinct output paths. At 1.0 the retrieved features supply the full fusion output. Perceived accent and classifier scores can vary non-monotonically across settings.

## Custom target references

```bash
python scripts/convert.py --input source.wav --reference-dir my_references --output custom.wav
```

Supply WAV or FLAC recordings you have permission to use. This builds a reference reservoir with the original feature-norm filter and sampling rule. The learned accent basis is still required. A small or unseen-accent reference set has different coverage from the fixed 50,000-frame banks. Paper performance is unverified for custom references.

## Batch conversion

Each input path in the CSV is absolute or relative to the manifest. Each utterance/target pair must be unique.

```csv
utt_id,input_wav,target_accent
example001,audio/source1.wav,korean
example002,audio/source2.wav,spanish
```

```bash
python scripts/convert_batch.py --manifest examples/example_manifest.csv --output-dir outputs/batch
python scripts/convert_batch.py --manifest examples/example_manifest.csv --output-dir outputs/batch --resume
```

Models and banks are reused inside each invocation. Resume checks configuration, source files, implementation, checkpoints, basis, banks and output hashes. Changed inputs require a new directory. Each attempt preserves its conversion and failure records.

## Reproducing experiments

The recommended public configuration is **historical-v4 + log-domain**. Use explicit `--profile historical-v4 --uot-solver legacy` for the historical POT behavior. The research comparison `--profile manuscript --uot-solver log-domain` changes the edit strength, cost, retrieval space and strides. POT stabilized remains a diagnostic. The stable solver is a numerical revision of the implementation. [Implementation differences](docs/IMPLEMENTATION_NOTES.md)

```bash
bash reproduction/reproduce_main.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
```

The fixed manifest contains 1,000 sources and five alternative targets per source. The repository provides main operating points, ablation, a 1,500-pair gamma sweep, per-accent tables, speaker-disjoint four-fold validation and a paired solver comparison. [Experiment commands and protocols](reproduction/README.md)

Install evaluation dependencies with the setup script's `--evaluation` option and download the evaluator checkpoints. The evaluator writes pair-level metrics, denominators, per-target summaries and model provenance. Historical WER and CER use the source's Whisper-base transcript. ECAPA and Resemblyzer are separate speaker verifiers. Target accuracy measures classifier decisions. [Evaluation and table export](docs/EVALUATION.md)

## Results

| Evidence | Pairs | WER | CER | STOI | ECAPA | Resemblyzer | Target accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archived August merged table, historical operating point | 5,000 | 16.03% | 8.30% | .8020 | .5827 | .8003 | 38.96% |
| Fixed6 validation, legacy · locked dev basis | 5000 | 16.10% | 8.40% | 0.8020 | 0.5557 | 0.8003 | 1954/5000 |
| Fixed6 validation, recommended · locked dev basis | 5000 | 16.06% | 8.35% | 0.8020 | 0.5558 | 0.8004 | 1947/5000 |
| RC2 diagnostic, legacy | 120 | 14.30% | 5.68% | .7938 | .5473 | .7991 | 55/120 |
| RC2 diagnostic, log-domain | 120 | 14.13% | 5.76% | .7938 | .5477 | .7996 | 55/120 |
| RC2 diagnostic, Stage 2 alone | 120 | 14.04% | 5.69% | .7937 | .5475 | .7997 | 54/120 |

The fixed6 validation uses the same protocol and the same locked dev basis for both solvers. [Full diagnostics and runtimes](docs/FIXED6_VALIDATION.md)

All 120 diagnostic log-domain solves converged. The legacy backend returned waveforms after numerical failure on all 120. POT stabilized rejected all 120. The paper's reported SECS of .583 agrees after rounding with the archived ECAPA score. The manuscript names Resemblyzer. The original final basis and the identity of every historical evaluator binary remain unresolved. [Validation](docs/VALIDATION.md)

## License and acknowledgements

Public release of the PACE-specific code awaits author and institutional approval. The repository retains separate upstream notices. Derived banks, basis files and recordings require a separate distribution decision. [License status](LICENSE_STATUS.md) · [Asset terms](ASSET_LICENSES.md)

PACE-AC uses WavLM, kNN-VC, HiFi-GAN, POT and L2-ARCTIC. Evaluation uses OpenAI Whisper, JiWER, pystoi, SpeechBrain ECAPA, Resemblyzer and the six-accent DistilHuBERT classifier. [Third-party notices](THIRD_PARTY_NOTICES.md)

```bibtex
@inproceedings{qu2026pace,
  title={Partial Accent-Control Editing in Frozen Speech Representations for Accent Conversion},
  author={Qu, Yangyang and Panariello, Michele and Todisco, Massimiliano and Evans, Nicholas},
  booktitle={IEEE Spoken Language Technology Workshop (SLT)},
  year={2026}
}
```
