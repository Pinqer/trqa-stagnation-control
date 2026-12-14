#!/usr/bin/env bash
set -euo pipefail

# One-shot uv environment & model-cache setup for Radboud csedu cluster.
# Keeps all caches and venv inside /vol/csedu-nobackup (5TB+) instead of 5GB $HOME.

COURSE_DIR="/vol/csedu-nobackup/course/I00041_informationretrieval"
USER_DIR="${COURSE_DIR}/users/${USER}"
REPO_DIR="${1:-$PWD}"

mkdir -p \
  "${USER_DIR}/caches/uv" \
  "${USER_DIR}/caches/pip" \
  "${USER_DIR}/caches/uv-python" \
  "${USER_DIR}/caches/hf" \
  "${USER_DIR}/caches/xdg"

export UV_CACHE_DIR="${USER_DIR}/caches/uv"
export PIP_CACHE_DIR="${USER_DIR}/caches/pip"
export UV_PYTHON_INSTALL_DIR="${USER_DIR}/caches/uv-python"
export HF_HOME="${USER_DIR}/caches/hf"
export HF_DATASETS_CACHE="${USER_DIR}/caches/hf"
export XDG_CACHE_HOME="${USER_DIR}/caches/xdg"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

VENV_DIR="${USER_DIR}/.venv"
uv venv --python 3.12 "${VENV_DIR}"

uv pip install --python "${VENV_DIR}/bin/python" \
  -r "${REPO_DIR}/src/total-recall-qa/evaluation_requirements.txt"

uv pip install --python "${VENV_DIR}/bin/python" \
  scikit-learn joblib vllm bitsandbytes

# Pre-cache HuggingFace models on the login node so GPU jobs start immediately offline.
"${VENV_DIR}/bin/python" -c "
from huggingface_hub import snapshot_download
for repo in (
    'Qwen/Qwen2.5-7B-Instruct-AWQ',
    'cross-encoder/ms-marco-MiniLM-L-6-v2',
    'sentence-transformers/all-MiniLM-L6-v2',
):
    print('Caching:', repo)
    snapshot_download(repo)
"

echo "Setup complete. Activate with: source ${VENV_DIR}/bin/activate"
