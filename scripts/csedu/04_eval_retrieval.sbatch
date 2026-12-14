#!/bin/bash
#SBATCH --job-name=trqa-ret-eval
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-small
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_ret_%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

SPLIT="${SPLIT:-val}"
OFFSET="${OFFSET:-0}"
LIMIT="${LIMIT:-200}"
RERANKER_DEVICE="${RERANKER_DEVICE:-cuda}"
QUERY_MAX_LENGTH="${QUERY_MAX_LENGTH:-64}"
PER_QUERY_OUT="${PER_QUERY_OUT:-}"

COURSE_DIR="/vol/csedu-nobackup/course/I00041_informationretrieval"
USER_DIR="${COURSE_DIR}/users/${USER}"
CORPUS_PATH="${COURSE_DIR}/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
INDEX_DIR="${USER_DIR}/indices"
OUT_TAG="${LIMIT:-all}"
if [ "${LIMIT}" = "0" ] || [ -z "${LIMIT}" ]; then
  OUT_TAG="all"
fi
OUT_NAME="${OUT_NAME:-retrieval_${SPLIT}_off${OFFSET}_lim${OUT_TAG}.json}"
OUT_JSON="${OUT_JSON:-${USER_DIR}/outputs/${OUT_NAME}}"

if [ "${SPLIT}" = "val" ]; then
  DATASET_FILE="src/total-recall-qa/dataset/TRQA/wiki2/validation/queries_wiki2_val.jsonl"
  QRELS_FILE="src/total-recall-qa/dataset/TRQA/wiki2/validation/trec_qrels_wiki2_val.txt"
else
  DATASET_FILE="src/total-recall-qa/dataset/TRQA/wiki2/test/queries_wiki2_test.jsonl"
  QRELS_FILE="src/total-recall-qa/dataset/TRQA/wiki2/test/trec_qrels_wiki2_test.txt"
fi

export TMPDIR="/tmp/${USER}_ret_${SLURM_JOB_ID}"
export HF_HOME="${USER_DIR}/caches/hf"
export HF_DATASETS_CACHE="${USER_DIR}/caches/hf"
export XDG_CACHE_HOME="${USER_DIR}/caches/xdg"
export _JAVA_OPTIONS="-Xms512m -Xmx3g -XX:+UseSerialGC"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false

mkdir -p logs "${USER_DIR}/outputs" "${TMPDIR}"
source "${USER_DIR}/.venv/bin/activate"

EXTRA_ARGS=()
if [ -n "${LIMIT}" ] && [ "${LIMIT}" -gt 0 ] 2>/dev/null; then
  EXTRA_ARGS+=(--limit "${LIMIT}")
fi
if [ -n "${PER_QUERY_OUT}" ]; then
  EXTRA_ARGS+=(--per_query_out "${PER_QUERY_OUT}")
fi

python -m src.phase1.eval_retrieval \
  --dataset_file "${DATASET_FILE}" \
  --qrels "${QRELS_FILE}" \
  --index_dir "${INDEX_DIR}" \
  --corpus_path "${CORPUS_PATH}" \
  --out_json "${OUT_JSON}" \
  --reranker_device "${RERANKER_DEVICE}" \
  --query_max_length "${QUERY_MAX_LENGTH}" \
  --offset "${OFFSET}" \
  "${EXTRA_ARGS[@]}"

rm -rf "${TMPDIR}" 2>/dev/null || true
