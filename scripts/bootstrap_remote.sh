#!/usr/bin/env bash
set -euo pipefail
export PIP_CACHE_DIR="$PWD/cache/pip"
export HF_HOME="$PWD/cache/huggingface"
export VLLM_CACHE_ROOT="$PWD/cache/vllm"
# Run from a project-specific directory on Linux x86_64; no system changes.
python3 -m venv --without-pip venv
curl -fL https://bootstrap.pypa.io/get-pip.py -o get-pip.py
venv/bin/python get-pip.py
if [ -f configs/requirements-measured.txt ]; then
  venv/bin/pip install -r configs/requirements-measured.txt
else
  venv/bin/pip install 'https://github.com/vllm-project/vllm/releases/download/v0.8.5.post1/vllm-0.8.5.post1%2Bcu121-cp38-abi3-manylinux1_x86_64.whl' 'transformers==4.51.3' 'huggingface-hub==0.30.2' 'numpy<2' 'openai==1.78.1' 'setuptools<81' 'pandas==2.2.3' 'datasets==3.6.0' --extra-index-url https://download.pytorch.org/whl/cu121
fi
# Ubuntu 22.04 / Python 3.10 runtime headers for Triton, extracted locally.
if [ ! -f /usr/include/python3.10/Python.h ]; then
  mkdir -p runtime-headers
  (cd runtime-headers && apt-get download libpython3.10-dev && for package in *.deb; do dpkg-deb -x "$package" .; done)
fi
mkdir -p upstream
curl -fL https://codeload.github.com/vllm-project/vllm/tar.gz/3015d5634e74d59704e2b39bab0dbe2e6f86a38a -o upstream.tar.gz
tar -xzf upstream.tar.gz --strip-components=1 -C upstream
# Make pristine upstream visible to CPU integration tests.
mkdir -p work
ln -s ../upstream work/vllm
# Apply only after CPU tests pass, to the exact installed Python source.
venv/bin/python -m unittest discover -s tests -v
venv/bin/python scripts/apply_patch.py "$(venv/bin/python -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("vllm").origin).parent.parent)')"
