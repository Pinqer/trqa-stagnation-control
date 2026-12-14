#!/bin/bash
#SBATCH --job-name=trqa-react
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-small
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=04:00:00
# Note: csedu-small caps mem at 15G; if host RAM ever needs >15G, switch to:
#   --qos=csedu-normal --mem=31G --time=12:00:00
#SBATCH --output=logs/slurm_react_%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Configurable arguments via sbatch --export or defaults:
MODE="${MODE:-baseline}"           # baseline | rule_blocker | adaptive
SPLIT="${SPLIT:-val}"               # val | test
OFFSET="${OFFSET:-0}"
LIMIT="${LIMIT:-250}"
CONTROLLER_DIR="${CONTROLLER_DIR:-}"
RERANKER_DEVICE="${RERANKER_DEVICE:-cuda}"
RULE_DUP_THRESHOLD="${RULE_DUP_THRESHOLD:-}"
RETRIEVER="${RETRIEVER:-rerank_l6}"
QUERY_MAX_LENGTH="${QUERY_MAX_LENGTH:-64}"
TEMPERATURE="${TEMPERATURE:-0.7}"

COURSE_DIR="/vol/csedu-nobackup/course/I00041_informationretrieval"
USER_DIR="${COURSE_DIR}/users/${USER}"
MODEL_REPO="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
CORPUS_PATH="${COURSE_DIR}/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
INDEX_DIR="${USER_DIR}/indices"
OUT_TAG="${LIMIT:-all}"
if [ "${LIMIT}" = "0" ] || [ -z "${LIMIT}" ]; then
  OUT_TAG="all"
fi
OUT_NAME="${OUT_NAME:-${MODE}_${SPLIT}_off${OFFSET}_lim${OUT_TAG}.jsonl}"
OUT_JSONL="${OUT_JSONL:-${USER_DIR}/outputs/${OUT_NAME}}"

if [ "${SPLIT}" = "val" ]; then
  DATASET_FILE="src/total-recall-qa/dataset/TRQA/wiki2/validation/queries_wiki2_val.jsonl"
else
  DATASET_FILE="src/total-recall-qa/dataset/TRQA/wiki2/test/queries_wiki2_test.jsonl"
fi

# Short private per-job /tmp dir (<70 chars with UUID so ZMQ IPC sockets never exceed 107 chars,
# and isolated from other students' /tmp/*.lock files).
export TMPDIR="/tmp/${USER}_vllm_${SLURM_JOB_ID}"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"

# Keep ALL caches out of 5GB $HOME and isolate per-job compile caches.
export HF_HOME="${USER_DIR}/caches/hf"
export HF_DATASETS_CACHE="${USER_DIR}/caches/hf"
export XDG_CACHE_HOME="${USER_DIR}/caches/xdg"
export VLLM_CACHE_ROOT="${USER_DIR}/caches/vllm_${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="${TMPDIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR}/inductor"
export VLLM_NO_USAGE_STATS=1

# Cap Pyserini's embedded JVM heap and CPU thread pools so total RSS stays well under 15G cgroup.
export _JAVA_OPTIONS="-Xms512m -Xmx3g -XX:+UseSerialGC"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export NO_PROXY="localhost,127.0.0.1"
export no_proxy="localhost,127.0.0.1"

mkdir -p logs "${USER_DIR}/outputs" "${HF_HOME}" "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" "${TMPDIR}"
source "${USER_DIR}/.venv/bin/activate"

# Resolve local snapshot path on disk so os.path.isdir(...) is True inside vLLM:
# completely bypasses vLLM's /tmp get_lock() and avoids any HuggingFace network calls on the GPU node.
LOCAL_MODEL_DIR=$(python -c "
import os
from huggingface_hub import snapshot_download
m = '${MODEL_REPO}'
if os.path.isdir(m):
    print(m)
else:
    try:
        print(snapshot_download(m, local_files_only=True))
    except Exception:
        print(snapshot_download(m))
")
echo "Resolved local model dir: ${LOCAL_MODEL_DIR}"

# Pick an OS-guaranteed free port bound strictly to 127.0.0.1 (prevents shared-node port collisions/hijacks).
PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')

# Start vLLM on 11.26GB RTX 2080 Ti:
# - Omit --quantization awq so vLLM reads config.json and auto-selects fast awq_marlin on sm_75.
# - 0.68 (~7.65GB) + --max-num-seqs 8 leaves ~3.6GB free VRAM for CrossEncoder(MiniLM-L6) + 2nd CUDA context.
vllm serve "${LOCAL_MODEL_DIR}" \
  --served-model-name "${MODEL_REPO}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --dtype half \
  --enforce-eager \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.68 \
  --max-model-len 6144 \
  > "logs/vllm_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!

_CLEANED=0
cleanup() {
  [ "${_CLEANED}" -eq 1 ] && return 0
  _CLEANED=1
  set +e
  if [ -n "${VLLM_PID:-}" ]; then
    pkill -P "${VLLM_PID}" 2>/dev/null || true
    kill "${VLLM_PID}" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      kill -0 "${VLLM_PID}" 2>/dev/null || break
      sleep 1
    done
    pkill -9 -P "${VLLM_PID}" 2>/dev/null || true
    kill -9 "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  rm -rf "${TMPDIR}" "${VLLM_CACHE_ROOT}" 2>/dev/null || true
}
trap cleanup EXIT TERM INT

# Wait up to 1200s (20 min) for vLLM /v1/models to list our exact served model AND verify our PID is still alive.
# Simultaneous Slurm jobs reading Python libs + 5.2GB weights over shared NFS can take ~5-12+ min on cold nodes.
READY=0
for i in $(seq 1 600); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "vLLM exited early:"
    tail -n 40 "logs/vllm_${SLURM_JOB_ID}.log"
    exit 1
  fi
  if curl -sf --max-time 2 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -qF "${MODEL_REPO}"; then
    if kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "vLLM ready on 127.0.0.1:${PORT} (after $((i * 2))s)"
      READY=1
      break
    fi
  fi
  if [ $((i % 30)) -eq 0 ]; then
    echo "Waiting for vLLM startup... ($((i * 2))s elapsed)"
  fi
  sleep 2
done

if [ "${READY}" -ne 1 ]; then
  echo "vLLM timed out after 1200s:"
  tail -n 40 "logs/vllm_${SLURM_JOB_ID}.log"
  exit 1
fi

EXTRA_ARGS=()
if [ -n "${LIMIT}" ] && [ "${LIMIT}" -gt 0 ] 2>/dev/null; then
  EXTRA_ARGS+=(--limit "${LIMIT}")
fi
if [ -n "${CONTROLLER_DIR}" ]; then
  EXTRA_ARGS+=(--controller_dir "${CONTROLLER_DIR}")
fi
if [ -n "${RULE_DUP_THRESHOLD}" ]; then
  EXTRA_ARGS+=(--rule_dup_threshold "${RULE_DUP_THRESHOLD}")
fi

python -m src.phase2.agent_runner \
  --mode "${MODE}" \
  --dataset_file "${DATASET_FILE}" \
  --output_jsonl "${OUT_JSONL}" \
  --split "${SPLIT}" \
  --retriever "${RETRIEVER}" \
  --reranker_device "${RERANKER_DEVICE}" \
  --query_max_length "${QUERY_MAX_LENGTH}" \
  --index_dir "${INDEX_DIR}" \
  --corpus_path "${CORPUS_PATH}" \
  --retrieval_topk 3 \
  --vllm_url "http://127.0.0.1:${PORT}/v1" \
  --model_name "${MODEL_REPO}" \
  --temperature "${TEMPERATURE}" \
  --offset "${OFFSET}" \
  "${EXTRA_ARGS[@]}"
