# Mitigating Reasoning Stagnation in Low-Resource Deep Research Agents on Total Recall QA

Code, Slurm cluster scripts, and evaluation tools for the `NWI-I00041` Information Retrieval project at Radboud University (**Eric Björling** & **AbduRahim Shaikh**).

We reproduce **TRQA-Wiki2** (`n = 1,258` test queries; 5.9M partial Wikipedia passages) on one 11.26 GB RTX 2080 Ti using 4-bit `Qwen/Qwen2.5-7B-Instruct-AWQ` (`vLLM`), identify and fix a hardcoded `max_length = 64` cross-encoder truncation bug (`ml64` vs. `ml512`), and compare rule-based duplicate blocking against a 9-feature CPU Logistic Regression controller paired with MMR (`alpha = 0.6`) query redirection.

## Key Results (`TRQA-Wiki2` Sealed Test, `n = 1,258`)

### Standalone Entity Retrieval

| Retriever | R@3 | R@10 | R@50 | R@100 | R@1k | Hit@100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (`k1=0.9, b=0.4`) | **5.20** | **10.89** | 19.54 | 23.86 | 41.97 | 56.28 |
| BM25 + MiniLM (`ml64`) | 2.45 | 6.29 | 15.67 | 19.77 | 41.97 | 51.67 |
| BM25 + MiniLM (`ml512`) | 3.99 | 10.53 | **23.96** | **30.21** | 41.97 | **67.73** |

- Fixing truncation (`ml64 -> ml512`) increases MiniLM-L6 `R@100` by `+10.44 pp` (`p = 2.28e-73`) and `Hit@100` by `+16.06 pp` (`p = 7.85e-43`).

### End-to-End Agents (`ml512`, `temp = 0.7`)

| System | EM | SM10 | SM20 | SM50 | SM90 | Ent. Rec. | Exec / Prop | Backend | Micro Red. | Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SingleRetrieval (`K=50`) | 9.06 | 21.70 | 25.12 | 46.50 | 80.37 | 23.96 | 1.00 / 1.00 | 1.00 | 0.00 | 0.000 |
| Baseline ReAct | 4.93 | 15.50 | 16.69 | 25.20 | 43.64 | 6.40 | 2.28 / 2.28 | 2.28 | 9.03 | **0.249** |
| Rule Blocker (`0.98`) | 5.48 | 16.53 | 17.73 | **27.03** | **46.26** | 6.29 | **2.19** / 2.42 | **2.19** | 11.22 | 0.256 |
| Adaptive (Ours) | **6.52** | **17.17** | **18.36** | 26.63 | **46.26** | **6.65** | 2.42 / 2.42 | 3.13 | **1.84** | 0.254 |

- Adaptive control reduces micro redundancy by **80%** (`9.03% -> 1.84%`, macro `p = 2.29e-25`) and improves entity recall on intervened test queries (`n = 417`, `+1.75 pp`: `3.78% -> 5.53%`) at `+37%` backend calls (`2.28 -> 3.13` per query).
- A subset check and unseen `temp = 0.0` validation run (`n = 200`, queries `200..399`) confirm that the `temp = 0.7` EM gain comes mostly from sampling noise (`0/79` vs. `0/79` intervened EM at `temp = 0.0`), while micro redundancy decreases by **83%** (`12.28% -> 2.03%`, macro `p = 3.58e-7`) and intervened entity recall improves by **`+1.54 pp`** (`4.43% -> 5.97%`).

## Layout

- `src/phase1/` — Standalone retrieval (`eval_retrieval.py`) and one-shot `K=50` baseline (`single_retrieval.py`).
- `src/phase2/` — 9-feature extractor (`features.py`), controller trainer/wrapper (`train_controller.py`, `controller.py`), rule blocker (`rule_blocker.py`), MMR redirector (`redirector.py`), and unified `ReAct` runner (`agent_runner.py`).
- `src/eval/` — JSONL trajectory logger (`trajectory_logger.py`), diagnostic metrics (`metrics.py`), and paired significance tests (`significance.py`).
- `scripts/csedu/` — `uv` setup, partial BM25 indexing, and Slurm job scripts.

## Usage

Clone the upstream TRQA benchmark into `src/total-recall-qa`:

```bash
git clone https://github.com/mahta-r/total-recall-qa src/total-recall-qa
```

Then use the scripts in `scripts/csedu/` to set up the environment (`01_setup_env.sh`), build the partial BM25 index (`02_build_bm25_partial.sbatch`), and run Phase 1 (`04_eval_retrieval.sbatch`, `05_run_single_retrieval.sbatch`) and Phase 2 (`03_run_react_vllm.sbatch`, `src/phase2/train_controller.py`).

## Acknowledgments

Built on the [TRQA benchmark](https://github.com/mahta-r/total-recall-qa) (Rafiee et al., SIGIR 2026) and inspired by retrieval-aware agent control (Soudani et al., 2026).
