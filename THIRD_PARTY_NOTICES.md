# Third-party notices

| Component | Origin and notice |
|---|---|
| WavLM | Microsoft Research. The vendored notice is preserved in [licenses/WavLM.txt](licenses/WavLM.txt). [Upstream](https://github.com/microsoft/unilm/tree/master/wavlm) |
| kNN-VC | Stellenbosch University MediaLab. The supplied MIT-style notice includes an additional condition. Retain the complete wording in [licenses/knn-vc.txt](licenses/knn-vc.txt). [Upstream](https://github.com/bshall/knn-vc) |
| HiFi-GAN | Jungil Kong and contributors, MIT. [Retained notice](licenses/HiFi-GAN.txt) · [Upstream](https://github.com/jik876/hifi-gan) |
| POT | Python Optimal Transport contributors, MIT. POT 0.9.3 supplies the legacy backend. [License](https://github.com/PythonOT/POT/blob/master/LICENSE) |
| OpenAI Whisper | OpenAI, MIT. Multilingual base supplies content metrics. Small supplies crossfit Whisper-Utt features. [Project and terms](https://github.com/openai/whisper) |
| SpeechBrain | ECAPA-TDNN from VoxCeleb, model card Apache-2.0. [Model card](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) |
| Resemblyzer | Resemble AI and contributors, Apache-2.0. The Python package contains the speaker encoder checkpoint. [License](https://github.com/resemble-ai/Resemblyzer/blob/master/LICENSE) |
| Accent classifier | Six-way DistilHuBERT classifier by kaysrubio, model card Apache-2.0. [Model card](https://huggingface.co/kaysrubio/accent-id-distilhubert-finetuned-l2-arctic2) |
| Metrics | JiWER supplies error rates; pystoi supplies intelligibility scoring. [JiWER](https://github.com/jitsi/jiwer) · [pystoi](https://github.com/mpariente/pystoi) |
| L2-ARCTIC | Corpus authors, attribution/non-commercial terms. [Official corpus and access](https://psi.engr.tamu.edu/l2-arctic-corpus/) |

## PACE-AC license and asset distribution

The authors and EURECOM have yet to approve a complete license for the PACE-specific code. An earlier incomplete MIT notice does not establish a grant. The upstream notices above apply to their respective components; retain them when using the vendored code.

Download model weights from the original publishers. L2-ARCTIC carries CC BY-NC 4.0 conditions. Public redistribution of the specific learned basis, preprocessing arrays and target banks awaits separate written approval. The fixed manifests contain dataset-relative recording identifiers and speaker labels; their institutional distribution review is also outstanding. The repository provides local construction instructions and omits recordings, transcripts, weights and generated speech. [Build the assets](docs/DATA_AND_MODELS.md)
