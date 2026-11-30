# Preparing references

Obtain authorized access to L2-ARCTIC and unpack each speaker under a common root (for example `ABA/wav/arctic_a0034.wav`). Native recordings are accepted. To compare with the historical server run, use its 16 kHz audio mirror or verify your own resampling against that mirror. Provide the original speaker/transcript directories for crossfit ground-truth metrics.

```bash
python scripts/prepare_l2arctic.py --data-root "$PACE_DATA_ROOT" --output data/metadata.csv
python scripts/rebuild_assets.py --metadata data/metadata.csv --data-root "$PACE_DATA_ROOT" --work-dir data/rebuild --asset-dir assets --checkpoint-dir checkpoints --device cpu
```

The portable rebuild marks the 1,000 fixed evaluation sources as test and excludes them from fitting. Source audio order, original frame-generation settings, fitting order and exact train membership can change the resulting basis and bank bytes. Preserve the generated metadata, assets and hashes for each experiment. Historical bank logs list 26,867 utterances; membership overlap with the original evaluation audio has not been ruled out.

1. Extract layer-6, 1,024-dimensional frame-level WavLM embeddings for training recordings.
2. Fit shrinkage LDA for the gender direction. Standardize training frames, fit one-hot accent PLS-DA, perform QR, project away the gender direction, and repeat QR. Save the basis and fit-time scaler.
3. Build a reservoir per accent from WavLM features. Remove nonfinite frames, filter the lowest within-utterance feature L2-norm quartile, sample up to 20 frames per utterance and keep up to 50,000 frames per accent with seed 1234.
4. Verify the basis and all six bank arrays and write a rebuild receipt.

The original frame-level fitter materializes full training matrices in RAM. Provide adequate memory and space for the extracted features. A reduced corpus is suitable for a functional test; its output is a separately identified local asset set. Custom references use the same bank builder and the configured learned basis. They need enough usable frames after striding for the requested neighbors. A custom reference label has no corresponding score in the six-way classifier.

## Inspect individual stages

The complete rebuild command selects training rows and verifies each stage. For step-by-step inspection with the training-only CSV that it produces, run these entry points with fresh output paths:

```bash
python scripts/extract_embeddings.py --metadata data/rebuild/training_only.csv --data-root "$PACE_DATA_ROOT" --output-dir data/frames --layer 6 --frame-level --device cpu
python scripts/learn_subspaces.py --metadata data/rebuild/training_only.csv --embedding-dir data/frames --output-dir assets/subspaces
python scripts/build_banks.py --metadata data/rebuild/training_only.csv --data-root "$PACE_DATA_ROOT" --output-dir assets/banks --device cpu --strict
```
