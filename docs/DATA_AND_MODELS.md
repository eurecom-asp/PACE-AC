# Data and models

## Environment and checkpoints

Use Linux x86_64 with Python 3.10. Select a non-default interpreter with `PYTHON=/path/to/python3.10 bash scripts/setup.sh`. The setup creates an isolated virtual environment. Use `--cpu` for CPU wheels or `--cuda` for the validated CUDA 12.1 build. For evaluation install the system ffmpeg executable on the machine that runs scoring and add `--evaluation`. Building a dependency from source may require a C compiler and Python headers.

WavLM-Large contains its encoder configuration. The prematched HiFi-GAN contains its synthesis projection. Both weights come from the kNN-VC v0.1 release and match the historical checkpoint hashes. The release includes the vocoder configuration. The fixed asset registry records expected file sizes, checksums and publisher revisions. [File manifest](../assets/manifest.json) · [Component configuration](../assets/model_components.json)

```bash
python scripts/download_models.py --inference-only
python scripts/download_models.py --all --output-dir checkpoints
python scripts/download_models.py --all --verify-only
```

The downloader verifies existing files and works offline with a complete cache. Conversion accepts `--checkpoint-dir` and `--asset-dir`. Authorized holders of the historical private archive may use `python scripts/download_assets.py --archive /path/to/archive.tar.gz` followed by `python scripts/check_assets.py --historical`. New users can build the required assets locally.

## Build from L2-ARCTIC

Obtain authorized access to the corpus and unpack each speaker under a common root, for example `ABA/wav/arctic_a0034.wav`. Native recordings are accepted. The fixed6 validation used a 16 kHz audio mirror. Keep speaker transcripts for the crossfit evaluation. [Corpus access](https://psi.engr.tamu.edu/l2-arctic-corpus/)

```bash
export PACE_DATA_ROOT=/path/to/L2-ARCTIC
python scripts/rebuild_assets.py --data-root "$PACE_DATA_ROOT" --device cpu
```

The builder excludes all 1,000 fixed6 evaluation sources from fitting. It extracts layer-6 WavLM frames, fits a gender direction with shrinkage LDA, standardizes the frames and fits one-hot accent PLS-DA. QR, gender-direction removal and a second QR produce a 1,024 × 4 accent basis. The scaler and gender direction are construction artifacts. Inference applies the learned basis to raw features.

For each accent the bank builder filters nonfinite frames and the lowest within-utterance feature-norm quartile. It samples up to 20 frames per recording and keeps up to 50,000 per accent using reservoir sampling with seed 1234. Frame-level fitting loads the training matrices into RAM. Use fresh work/output directories, keep the metadata and generated checksums, and budget disk space for embeddings. The historical bank log counts 26,867 utterances; exact overlap with historical evaluation recordings remains unresolved.

## Small corpus example
For a functional demo on a CPU machine, use one authorized training utterance per speaker. With the 24-speaker corpus used in validation, this produced 80 retained frames per accent. It does not reproduce the archived 50,000-frame banks. Use distinct directories to preserve both versions.

```bash
python scripts/prepare_l2arctic.py --data-root "$PACE_DATA_ROOT" --output data/metadata.csv
python - <<'PY'
import pandas as pd
metadata = pd.read_csv("data/metadata.csv")
training = metadata.loc[metadata["split"] == "train"]
training.groupby("speaker", sort=False).head(1).to_csv("data/demo-train.csv", index=False)
PY
python scripts/rebuild_assets.py --data-root "$PACE_DATA_ROOT" --metadata data/demo-train.csv --work-dir data/demo-work --asset-dir data/demo-assets --device cpu
python scripts/convert.py --input source.wav --target-accent korean --asset-dir data/demo-assets --output small-demo.wav
```

The full-corpus and small-corpus builds use the same scripts. A custom reference bank still needs a learned basis and enough usable frames after striding for the requested neighbors. Its target label has no corresponding class in the fixed six-way evaluator. [Access and redistribution terms](../THIRD_PARTY_NOTICES.md)
