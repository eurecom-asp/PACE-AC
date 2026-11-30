<div align="center">

# PACE-AC

### Partial Accent-Control Editing in Frozen Speech Representations for Accent Conversion

Yangyang Qu · Michele Panariello · Massimiliano Todisco · Nicholas Evans

**EURECOM · IEEE SLT 2026**

[![Paper on arXiv](https://img.shields.io/badge/arXiv-2609.22031-b31b1b?style=flat)](https://arxiv.org/abs/2609.22031)
[![EURECOM publication](https://img.shields.io/badge/EURECOM-Publication-24598a?style=flat)](https://www.eurecom.fr/en/publication/8985)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab?style=flat)](https://www.python.org/downloads/release/python-3100/)
[![Lightweight CPU tests](https://github.com/eurecom-asp/PACE-AC/actions/workflows/tests.yml/badge.svg)](https://github.com/eurecom-asp/PACE-AC/actions/workflows/tests.yml)

</div>

## Overview

PACE-AC edits the accent-predictive component of a frozen WavLM representation using unbalanced optimal transport. For each edited frame, it retrieves neighbors from a bank of non-parallel target-accent speech. A fusion weight controls how far the frame moves toward those neighbors before a frozen HiFi-GAN synthesizes the waveform. The same encoder and synthesizer serve all six target accents, without training an accent-conditioned generator.

## Installation

The verified setup uses **Linux x86_64, Python 3.10, and CPU or NVIDIA CUDA**.
From a shell with Python 3.10 available as `python3`:

```bash
git clone https://github.com/eurecom-asp/PACE-AC.git
cd PACE-AC
bash scripts/setup.sh
source .venv/bin/activate
```

## Quick Start

Download the two frozen backbones. Build the accent basis and reference banks once from an authorized copy of L2-ARCTIC, then supply your own source recording:

```bash
python scripts/download_models.py --inference-only
export PACE_DATA_ROOT=/path/to/L2-ARCTIC
python scripts/rebuild_assets.py --data-root "$PACE_DATA_ROOT" --device cpu
python scripts/convert.py --input source.wav --target-accent korean --output converted.wav
```

The corpus root should contain directories such as `ABA/wav/`. For a first conversion on a smaller machine, follow the 24-recording example in [Data and models](docs/DATA_AND_MODELS.md#small-corpus-example).

## Usage

Targets are `arabic`, `chinese` (also `mandarin`), `hindi`, `korean`, `spanish`, and `vietnamese`. The default fusion weight is 0.7. Higher gamma gives the retrieved frames more weight.

```bash
python scripts/convert.py --input source.wav --target-accent korean --gamma 0.5 --output blend.wav
python scripts/convert.py --input source.wav --reference-dir my_references/ --output custom.wav
python scripts/convert_batch.py --manifest examples/example_manifest.csv --output-dir outputs/batch
```

Custom references use the learned basis and form a separate bank from your authorized audio. For batch conversion, supply an `utt_id,input_wav,target_accent` CSV. Relative audio paths resolve from the manifest directory. Add `--resume` to continue a matching run.

## Reproducing Experiments

```bash
bash reproduction/reproduce_main.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
```

The main suite runs the fixed operating points. For ablations, the gamma sweep, four-fold speaker-disjoint evaluation, historical solver settings and scoring, see [Reproducibility](docs/REPRODUCIBILITY.md) and [Evaluation](docs/EVALUATION.md).

## Results

**Matched validation on the full 5,000-pair protocol.** Both solvers used the same recordings, frozen models and archived dev basis.

| Solver | WER | CER | STOI | ECAPA | Resemblyzer | Target accuracy | UOT convergence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy | 16.10% | 8.40% | 0.8020 | 0.5557 | 0.8003 | 39.08% | 0/5000 |
| Log-domain (default) | 16.06% | 8.35% | 0.8020 | 0.5558 | 0.8004 | 38.94% | 5000/5000 |

Log-domain UOT converged on every pair, with conversion metrics close to the legacy run. Exact reproduction of the published tables remains unconfirmed. [Validation](docs/VALIDATION.md) · [Implementation differences](docs/REPRODUCIBILITY.md#implementation-differences)

## Citation

```bibtex
@inproceedings{qu2026pace,
  title={Partial Accent-Control Editing in Frozen Speech Representations for Accent Conversion},
  author={Qu, Yangyang and Panariello, Michele and Todisco, Massimiliano and Evans, Nicholas},
  booktitle={IEEE Spoken Language Technology Workshop (SLT)},
  year={2026}
}
```

## License & Acknowledgements

The license for PACE-AC code awaits author and institutional approval. We thank the WavLM, kNN-VC, HiFi-GAN, POT and L2-ARCTIC contributors. The historical banks and basis require separate redistribution clearance. [Third-party notices and asset terms](THIRD_PARTY_NOTICES.md)
