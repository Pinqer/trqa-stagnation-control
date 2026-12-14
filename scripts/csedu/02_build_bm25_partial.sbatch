#!/bin/bash
#SBATCH --job-name=trqa-bm25-partial
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-normal
#SBATCH --cpus-per-task=12
#SBATCH --mem=31G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm_bm25_%j.out

set -euo pipefail

COURSE_DIR="/vol/csedu-nobackup/course/I00041_informationretrieval"
USER_DIR="${COURSE_DIR}/users/${USER}"
CORPUS_FILE="${COURSE_DIR}/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
INDEX_DIR="${USER_DIR}/indices/bm25_index"
TMP_INPUT="${USER_DIR}/tmp_bm25_input"

mkdir -p logs "${INDEX_DIR}" "${TMP_INPUT}"
ln -sf "${CORPUS_FILE}" "${TMP_INPUT}/corpus.jsonl"

source "${USER_DIR}/.venv/bin/activate"

python -m pyserini.index.lucene \
  --collection JsonCollection \
  --input "${TMP_INPUT}" \
  --index "${INDEX_DIR}" \
  --generator DefaultLuceneDocumentGenerator \
  --threads 12 \
  --storePositions \
  --storeDocvectors \
  --storeRaw

rm -rf "${TMP_INPUT}"
echo "BM25 partial index built at: ${INDEX_DIR}"
