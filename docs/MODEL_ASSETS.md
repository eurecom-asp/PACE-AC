# Model and asset inventory

The machine-readable registry records expected byte length, SHA256, purpose, revision, upstream location and distribution status. Historical assets can be verified offline. [Manifest](../assets/manifest.json)

| Component | Inference role | Location |
|---|---|---|
| WavLM-Large | Frozen layer 6 encoder, 1,024 dimensions. Encoder configuration is embedded under `cfg`. | checkpoints/WavLM-Large.pt |
| Prematched HiFi-GAN | 16 kHz synthesis. The learned 1,024 to 512 input projection and convolutional weights are inside `generator`. | checkpoints/prematch_g_02500000.pt |
| Vocoder configuration | Sampling rate, hop and generator architecture | hifigan/config_v1_wavlm.json |
| Accent basis | Historical dev R4, 1,024 × 4. Inference uses raw WavLM features and the basis projector. | assets/subspaces/U_nat.npy |
| Gender direction, scaler mean and scale | Fit-time preprocessing and provenance | assets/subspaces/ |
| Target banks | Six float32 matrices of 50,000 × 1,024 prior to striding | assets/banks/bank_nat_LABEL.npy |

The registry identifies the exact dev basis used for the RC2 diagnostic and the paired validation. Later historical metadata references a skipped run. That record cannot identify the original paper's final basis. Upstream backbone downloads were checked against locally used bytes. The exact original training order for the dev basis is unknown. [Embedded model components](../assets/model_components.json)

The pinned evaluator set includes multilingual Whisper-base, Resemblyzer's packaged checkpoint, SpeechBrain ECAPA-VoxCeleb and the six-class L2-ARCTIC DistilHuBERT evaluator. Fold-specific independent Whisper-Utt evaluation uses multilingual Whisper-small. STOI uses pystoi without a checkpoint. Mandarin maps to Chinese. The April accent evaluator name is documented, while an immutable revision is available for the later August records. [Evaluation configuration](../configs/evaluation.yaml)

```bash
python scripts/download_models.py --inference-only --output-dir checkpoints
python scripts/download_models.py --evaluation --output-dir checkpoints
python scripts/download_models.py --all --verify-only --output-dir checkpoints
python scripts/check_assets.py --asset-dir assets --historical
```

Install evaluation requirements before verifying the packaged Resemblyzer weights. Valid cache files are reused. Partial downloads are checked in temporary files and atomically installed after verification. Rebuilt assets have new fingerprints. Omit `--historical` for structural validation.

The asset importer also accepts `--rebuild-from "$PACE_DATA_ROOT"` with optional device, checkpoint and work directories. A subsequent call verifies the saved local rebuild fingerprints.
