# Spending Reasoning Compute Wisely in Retrieval

**COMPSCI 646: Information Retrieval (Fall 2026, University of Massachusetts Amherst)**  
**Team:** Ashutosh Mishra, Dev Pathak, Onasvee Banarse, Unmesh Bhosale (`{amishra,devbrijenpat,obanarse,ubhosale}@umass.edu`)

This repository contains the notebooks, cost logs, evaluation tables, and final report for our cost-matched study of reasoning-intensive retrieval on the [BRIGHT](https://huggingface.co/datasets/xlangai/BRIGHT) benchmark.

## Research Questions

1. **RQ1 (Pareto Frontier & Complementarity):** Under a unified T4 GPU dollar-equivalent cost model, which pipelines across three reasoning families (LLM query expansion, reasoning-trained retrievers, and reasoning rerankers) lie on the quality-cost Pareto frontier, and do the families complement each other?
2. **RQ2 (Per-Query Routing):** Can a learned router using only cheap pre-reasoning signals (frozen query embeddings and BM25 score statistics) maximize net utility `E[u(q, p) - gamma * c(q, p)]` and outperform fixed pipelines at lower average cost?



## Dataset and Cost Model

- **Benchmark:** Three BRIGHT domains downloaded from Hugging Face (`xlangai/BRIGHT`): `pony` (112 queries, 7,894 docs), `psychology` (101 queries, 52,835 docs), and `biology` (103 queries, 57,359 docs), totaling `N = 316` queries. Evaluation uses official binary `gold_ids` qrels, runtime `excluded_ids` masking, and `pytrec_eval` (nDCG@10 primary, Recall@100 secondary).
- **Hardware Cost Model:** Measured on a single Google Colab T4 GPU (14.6 GB VRAM, CUDA 13.0) at `beta = $3.42e-5` per GPU-second (1.23 Colab units/T4-hour at $9.99/100 units).
  - Shared BM25/BGE pools and benchmark-provided GPT-4 rewrites: `$0` marginal cost.
  - MiniLM CE (`k=10`): `~$0.0004` per 1,000 queries.
  - ReasonIR-8B concat (marginal: query encode + FAISS search): `~$0.024-$0.026` per 1,000 queries (amortized corpus encoding is reported as sensitivity).
  - Rank1-3B (`k=10`): `~$0.15-$0.24` per 1,000 queries.
  - Rank1-7B-AWQ (`k=10`): `~$0.51` per 1,000 queries.

## How to Reproduce

All notebooks were developed for Google Colab with Google Drive mounted at `/content/drive/MyDrive/bright-cost-study`. Run them in numerical order:

1. **Notebooks `01` and `02` (T4 GPU runtime):**
   - `01_baselines_and_query_expansion.ipynb` installs Java 21 (`JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64`), Pyserini, `pytrec_eval`, and SentenceTransformers, exports BRIGHT data, builds BM25/BGE runs, runs query expansion, and runs MiniLM CE.
   - `02_rank1_7b_and_pareto_analysis.ipynb` uses a fresh T4 runtime with vLLM (do not mix vLLM and Pyserini in the same session) to run `Rank1-7B-AWQ` and merge Phase 2 cost logs.
2. **Notebook `03` (T4 GPU runtime):**
   - `03_reasonir8b_retrieval_and_reranking.ipynb` pins `transformers==4.51.3`, runs ReasonIR-8B in 4-bit quantization across all three domains, and applies MiniLM CE reranking on top.
3. **Notebook `04` (T4 GPU runtime, one model size per session):**
   - `04_rank1_size_ablation.ipynb` uses vLLM 0.34.0 with `VLLM_ENABLE_V1_MULTIPROCESSING=0` set before importing PyTorch. Run once for `0.5B` and restart the runtime before running `3B`.
4. **Notebook `05` (CPU runtime only):**
   - `05_router_study_and_error_analysis.ipynb` reads the saved per-query JSONs and cost logs, exports `results/qpuc_table.parquet`, trains all classical and PyTorch MLP routers under P1 and P2 CV, runs 10,000-resample paired bootstraps, exports the error-analysis sample, and generates the final figures.

## Summary of Main Results

### RQ1: Quality (nDCG@10 / Recall@100)
| Pipeline | Pony | Psychology | Biology |
|---|---:|---:|---:|
| BM25 (orig) | 0.0434 / 0.1722 | 0.1342 / 0.3769 | 0.1824 / 0.4205 |
| BM25 + GPT-4 (free pool) | 0.0759 / 0.2969 | 0.3615 / 0.6436 | **0.4556** / 0.7695 |
| ReasonIR-8B concat | 0.2123 / 0.4996 | **0.3744** / **0.7400** | 0.4246 / **0.8241** |
| ReasonIR concat + CE k=100 | **0.2582** / **0.4996** | 0.1679 / 0.7400 | 0.1189 / 0.8241 |
| Rank1-3B k=10 (4.4-7.1 GPU-s/q) | 0.0807 / -- | 0.3558 / -- | 0.4118 / -- |
| Rank1-7B k=10 (6.8-15.2 GPU-s/q) | 0.0852 / -- | 0.3360 / -- | 0.4155 / -- |

### RQ2: Router 5-Fold CV (`P2`, Marginal Cost, `gamma = 0.05`)
| Policy | nDCG@10 (Mean +/- SD) | Cost (GPU-s/q) | Net Utility |
|---|---:|---:|---:|
| `domain_rule_cv` | **0.3488 +/- 0.0151** | 0.426 | 0.3275 +/- 0.0130 |
| `logreg_25` (PCA-19 + stats) | 0.3451 +/- 0.0321 | 0.203 | **0.3349 +/- 0.0317** |
| `mlp_spec_25` (PyTorch) | 0.3322 +/- 0.0271 | 0.475 | 0.3084 +/- 0.0295 |
| `mlp_spec_772` (raw 772-d) | 0.3284 +/- 0.0269 | 0.428 | 0.3071 +/- 0.0277 |
| `best_fixed_global` | 0.3105 +/- 0.0281 | 0.531 | 0.2840 +/- 0.0151 |
| `random_matched_cost` | 0.2907 +/- 0.0254 | 0.203 | 0.2806 +/- 0.0251 |

All paired bootstrap differences between `logreg_25` and `domain_rule_cv` across `gamma in {0.0, 0.01, 0.02, 0.05, 0.1}` are non-significant (`+0.0074`, 95% CI `[-0.0114, +0.0259]` at `gamma = 0.05`).
