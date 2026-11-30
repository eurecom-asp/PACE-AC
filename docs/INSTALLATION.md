# Installation

Validated platform family: Linux x86_64 with Python 3.10. Specify the interpreter with the PYTHON environment variable if necessary. Install the system ffmpeg executable for evaluation. A C compiler and Python headers are needed when pip builds webrtcvad. Use matching PyTorch and Torchaudio wheels.

```bash
bash scripts/setup.sh --cpu --dev
source .venv/bin/activate
python -m pytest -q
```

For NVIDIA systems with a compatible driver, select `--cuda` for the CUDA 12.1 wheels. The default chooses CUDA when an NVIDIA device is visible. `--venv DIR` selects the virtual environment. `--evaluation` adds ASR, accent, speaker and intelligibility dependencies. Setup does not install into the shared interpreter. The editable install runs from the unpacked source tree. Activate the environment in each new shell.

Manual editable installation is supported after selecting a Python 3.10 environment and installing the matching PyTorch/Torchaudio wheel pair. Run `pip install -e .`. Keep the source tree available. Core pins include NumPy 1.26.4, SciPy 1.10.1 and POT 0.9.3. See the requirements files for model and development dependencies. Native macOS, Apple Silicon and MPS remain untested.
