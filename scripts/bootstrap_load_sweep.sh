#!/usr/bin/env bash
# Run from a NEW copy on a Linux x86_64 Python3.10 GPU host. No system changes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work cache/pip
export PIP_CACHE_DIR="$PWD/cache/pip"
if [[ "${1:-primary}" == newer ]]; then
  test ! -e newer-env
  python3 -m venv --without-pip newer-env
  curl -fL https://bootstrap.pypa.io/get-pip.py -o work/get-pip.py
  newer-env/bin/python work/get-pip.py
  newer_lock=configs/requirements-newer-measured.txt
  newer-env/bin/python -m pip install --dry-run --report work/newer-resolution.json \
    -r "$newer_lock"
  newer-env/bin/python -m pip install -r "$newer_lock"
  newer-env/bin/python -m pip check
  newer-env/bin/python -m pip freeze > work/newer-requirements.txt
  newer-env/bin/python -m xformers.info > work/newer-xformers-info.txt
  exit
fi
for target in stock-env patch-env; do
  test ! -e "$target"
  python3 -m venv --without-pip "$target"
  curl -fL https://bootstrap.pypa.io/get-pip.py -o work/get-pip.py
  "$target/bin/python" work/get-pip.py
  "$target/bin/python" -m pip install -r configs/requirements-measured.txt
  "$target/bin/python" -m pip check
done
test ! -e upstream-load-sweep
mkdir -p upstream-load-sweep
curl -fL https://codeload.github.com/vllm-project/vllm/tar.gz/3015d5634e74d59704e2b39bab0dbe2e6f86a38a -o work/upstream-load-sweep.tar.gz
tar -xzf work/upstream-load-sweep.tar.gz --strip-components=1 -C upstream-load-sweep
if [[ ! -e work/vllm && ! -L work/vllm ]]; then
  ln -s ../upstream-load-sweep work/vllm
fi
stock-env/bin/python - <<'PY'
import hashlib,sysconfig
from pathlib import Path
expected='ad1d442f23103658dfcf0666b6e34ec0f9972185be8012d2f9ac4b73347f5a1c'
p=Path(sysconfig.get_paths()['purelib'])/'vllm/core/scheduler.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,'stock scheduler is not pristine'
assert hashlib.sha256(Path('upstream-load-sweep/vllm/core/scheduler.py').read_bytes()).hexdigest()==expected
PY
patch_site="$(patch-env/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
patch-env/bin/python scripts/apply_patch.py "$patch_site"
stock-env/bin/python -m pip freeze > work/stock-requirements.txt
patch-env/bin/python -m pip freeze > work/patch-requirements.txt
if [[ ! -f /usr/include/python3.10/Python.h && ! -d runtime-headers ]]; then
  mkdir -p runtime-headers
  (cd runtime-headers && apt-get download libpython3.10-dev && for package in *.deb; do dpkg-deb -x "$package" .; done)
fi
