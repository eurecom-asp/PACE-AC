# Troubleshooting

- If WavLM or HiFi-GAN is missing, run the checkpoint downloader with the same checkpoint directory passed to the conversion command. A checksum mismatch requires the exact pinned file.
- If the basis or bank is missing, import an authorized archive or follow the local rebuild instructions. A small reference directory can provide too few frames after the retrieval stride. Supply more reference audio.
- On CPU-only hosts use `--cpu` for setup and `--device cpu` for inference. A CUDA visibility error should be checked inside the scheduler allocation.
- If NumPy, SciPy, POT or a C++ library fails to import, use a fresh isolated environment and the pinned dependency files. Remove shell-level package overrides before retrying.
- A resume rejection identifies changed configuration or input bytes. Use a fresh output directory for a new experiment.
- For a failed pair, inspect the attempt's conversions.jsonl, its UOT status, the error text and the signed manifest. Legacy numerical failure can coexist with a generated WAV.
