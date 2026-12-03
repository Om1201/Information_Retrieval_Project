# Cross-Lingual Conversational Information Retrieval over mMARCO

An end-to-end study and benchmark of **cross-lingual** and **multi-turn conversational** passage retrieval over **mMARCO** across **6 languages and 4 scripts** (`en`, `es`, `fr` · `ru` · `ar` · `hi`), extending the generative query expansion framework of [Macmillan-Scott et al. (arXiv:2511.19325v1)](2511.19325v1.pdf) with multilingual dense retrieval, LoRA adaptation, conversational query reformulation (**CL-mMARCO**), and cross-encoder re-ranking.

| Field | Details |
| :--- | :--- |
| **Course** | Information Retrieval (`IT550`) — Dhirubhai Ambani Institute of Information and Communication Technology (DAU), Gandhinagar |
| **Professor** | Dr. Sandip Modha |
| **Authors** | Dev Trivedi (`202301150`) · Om Chavda (`202301177`) |
| **Reference Paper** | O. Macmillan-Scott, R. Goworek, E. B. Özyiğit, [*Generative Query Expansion with Multilingual LLMs for Cross-Lingual Information Retrieval*](2511.19325v1.pdf) (`arXiv:2511.19325v1`) |
| **Project Artifacts** | [`notebook.ipynb`](notebook.ipynb) · [`report/report.pdf`](report/report.pdf) · [`report/main.tex`](report/main.tex) |

## 1. Problem Statement

Modern information retrieval systems must answer user queries across two common failure boundaries where classical search collapses:

1. **The Cross-Lingual and Cross-Script Barrier:** Valuable documents are often written in a different language or writing system from the user's query (for example, a Hindi query in Devanagari searching an English or Arabic corpus). Lexical matching methods such as **BM25** depend on exact token overlap and therefore fail whenever query and passage languages or scripts diverge.
2. **Context-Dependent Conversational Follow-Ups:** Real search sessions are multi-turn rather than isolated queries. Users ask elliptical follow-up questions (e.g., *"and what about its main effects?"*) that rely on prior user turns and system responses—sometimes across different languages in code-switched sessions. Without conversational context resolution, retrievers miss the information need entirely.
3. **Gaps in Existing Generative CLIR Studies:** Our reference paper ([`arXiv:2511.19325v1`](2511.19325v1.pdf)) investigates generative query expansion (pseudo-document generation with 4B–12B mLLMs) solely on **single-turn queries** with **BM25 lexical retrieval**, and explicitly notes three limitations: (i) dense embedding retrieval is left untested, (ii) translation vs. expansion effects are not isolated with a `translate_only` control, and (iii) conversational queries and second-stage neural re-ranking are not explored.

**Formal Task Formulation:** Given a parallel multilingual passage corpus (**mMARCO**) in six languages spanning four scripts—Latin (`en`, `es`, `fr`), Cyrillic (`ru`), Arabic (`ar`), and Devanagari (`hi`)—we seek to:
- Retrieve relevant passages across all **$6 \times 6 = 36$ query $\rightarrow$ corpus language pairs**;
- Resolve multi-turn conversational follow-ups in both monolingual and cross-lingual sessions (**CL-mMARCO**);
- Measure how much of the cross-lingual and conversational gap is closed by zero-shot vs. LoRA fine-tuned dense retrieval, hybrid rank fusion, conversational reformulation, small-mLLM generative query expansion (`T+E` vs. `E+T` with explicit controls), and multilingual cross-encoder re-ranking.


## 2. Objectives

1. **Unified 36-Pair CLIR Benchmark:** Build a reproducible end-to-end retrieval pipeline over mMARCO comparing sparse (`BM25`), zero-shot dense (`intfloat/multilingual-e5-base`), LoRA fine-tuned dense, and Reciprocal Rank Fusion (`RRF`) hybrid retrieval across all 36 language pairs using `Recall@k`, `MRR@k`, `nDCG@k`, and `MAP@k`.
2. **Synthetic Conversational CLIR Dataset (`CL-mMARCO`):** Construct and programmatically judge a multi-turn conversational layer anchored to judged mMARCO `(query, gold passage)` pairs covering both monolingual and code-switched cross-lingual sessions.
3. **Conversational Reformulation Evaluation (Setups A–D):** Benchmark four reformulators (**R0** raw follow-up, **R1** history concatenation, **R2** zero-shot LLM rewrite, **R3** LoRA fine-tuned `mT5` rewrite) against a **gold standalone oracle** using both intrinsic (`Token-F1`, `Script Match`) and downstream retrieval metrics.
4. **Reference Paper Reproduction & Control Isolation:** Reproduce the `T+E` (translate-then-expand) vs. `E+T` (expand-then-translate) generative query expansion ablation from [`arXiv:2511.19325v1`](2511.19325v1.pdf) using a compact `0.5B` generator (`Qwen2.5-0.5B-Instruct`), while adding `original_query`, `translate_only`, and `pseudo_only` controls to isolate translation from expansion.
5. **Cross-Encoder Re-Ranking & Statistical Verification:** Measure precision and recall gains from second-stage re-ranking (`BAAI/bge-reranker-v2-m3` over top-50 dense candidates) and verify all primary claims using **paired bootstrap significance tests** (`10,000` resamples).

---

## 3. What We Have Done

The entire project is implemented as a self-contained, restartable 40-stage pipeline in [`notebook.ipynb`](notebook.ipynb) (executed on a single `NVIDIA A100-SXM4-40GB MIG 3g.20gb`, `PyTorch 2.10.0+cu128`, total wall time `526 min`, run ID `20261201_043445`).

```mermaid
flowchart LR
    Data["mMARCO (6 langs)"] --> Sparse["BM25 + GQE"]
    Data --> Dense["mE5 Dense (ZS / LoRA)"]
    Data --> Conv["CL-mMARCO (R0-R3)"]
    Conv --> Dense
    Sparse --> RRF["RRF Hybrid"]
    Dense --> RRF
    Dense --> Rerank["bge-reranker-v2-m3"]
    Sparse --> Eval["Eval + Bootstrap"]
    RRF --> Eval
    Rerank --> Eval
```

### 3.1 Dataset Layer: `mMARCO` & `CL-mMARCO`
- **Natural Corpus (`mMARCO`, Google-translation variant):** Streamed all six collections (`en`, `es`, `fr`, `ru`, `ar`, `hi`) with uniform **stride-12 sampling**, yielding **736,819 aligned passages per language** with identical shared passage IDs (`pids`). From the 642 dev-small judged queries whose gold passage lies inside the sampled window, **540** form the evaluation set and **102** form the fine-tuning query pool (supplemented by **200,000** streamed training triples).
- **Dense Sub-Corpus (`300k` PIDs):** Constructed a shared 300,000-passage index containing all 644 gold passages, 4,850 top-10 English BM25 hard negatives, and random-sampled corpus passages so all six `300k × 768` float32 matrices fit cleanly in memory.
- **Conversational Layer (`CL-mMARCO`):** Generated **600 multi-turn sessions** (`100` per query language; 50% monolingual, 50% cross-lingual where the system turn quotes a gold passage fragment in the target corpus language) using `Qwen2.5-0.5B-Instruct` (`251` LLM-generated, `349` template fallback). Every session passed through four programmatic quality checks (`ctx_dep`: `353/600`, `lang_ok`: `600/600`, `anchor_ok`: `597/600`, `assumed`: `349/600`). **350 sessions passed** and were split 60/20/20 into **210 train / 70 dev / 70 test** (`41` cross-lingual + `29` monolingual test sessions).

### 3.2 First-Stage Retrievers (`36` Language Pairs Each)
- **BM25 (`scipy.sparse`):** Custom pure-Python inverted index (`k1=1.2, b=0.75`) using a language-agnostic Unicode `\w+` lowercased tokenizer over all 736,819 passages per language.
- **Zero-Shot Dense (`intfloat/multilingual-e5-base`):** 278M-parameter bi-encoder (`768`-d normalized embeddings using `"query: "` and `"passage: "` prefixes), scored via exact inner product.
- **LoRA Fine-Tuned Dense:** Attached LoRA adapters (`r=16, alpha=32, dropout=0.05` on `query/key/value`, **884,736 trainable parameters / 0.32%**) and trained with InfoNCE loss (`batch=32`, `lr=1e-4`, `1,500` steps) over **510 training pairs** combining cross-lingual in-batch negatives and BM25 hard negatives, restoring the best checkpoint by held-out probe MRR@10 (step `125`).
- **Hybrid Fusion (`RRF`):** Reciprocal Rank Fusion ($\sum (60 + \text{rank}_r)^{-1}$) merging `BM25` and `dense-ft` top-100 lists without requiring cross-retriever score calibration.

### 3.3 Conversational Query Reformulators (`R0–R3`) & Setups A–D
Each of the 70 test sessions was evaluated against the `dense-ft` retriever under five query formulations across Setups **A** (monolingual raw), **B** (monolingual reformulated), **C** (cross-lingual raw), and **D** (cross-lingual reformulated):
- **`R0_raw`:** Final follow-up turn verbatim (no context).
- **`R1_concat`:** Concatenation of up to the last 3 history turns plus the follow-up.
- **`R2_llm`:** Zero-shot rewrite prompted from `Qwen2.5-0.5B-Instruct` in the user's query language.
- **`R3_mt5`:** Supervised seq2seq rewrite using `google/mt5-small` fine-tuned with LoRA (`r=16, alpha=32`, `688,128` trainable params / `0.23%`, 3 epochs on the 210 train sessions).
- **`oracle_gold`:** Original judged mMARCO seed query.

### 3.4 Generative Query Expansion (Reference Paper Comparison)
Following [`arXiv:2511.19325v1`](2511.19325v1.pdf), we sampled **200 evaluation queries** round-robin across all 6 query languages (`34` en, `34` es, `33` each for `fr/ru/ar/hi`) and evaluated BM25 retrieval against the English corpus across five conditions using `Qwen2.5-0.5B-Instruct`:
`original_query`, `translate_only`, `pseudo_only`, `T+E_concat` (translate $\rightarrow$ expand in English), and `E+T_concat` (expand in source language $\rightarrow$ translate to English).

```mermaid
flowchart LR
    Q["Source Query"] -->|"E+T"| E1["Expand (src)"] --> T1["Translate (en)"] --> Out1["BM25 (0.175 R@10)"]
    Q -->|"T+E"| T2["Translate (en)"] --> E2["Expand (en)"] --> Out2["BM25 (0.115 R@10)"]
```

| Dimension | Reference Paper ([`arXiv:2511.19325v1`](2511.19325v1.pdf)) | This Project |
| :--- | :--- | :--- |
| **Generator Scale** | `Aya Expanse 8B`, `Gemma 3 4B`, `Gemma 3 12B` | Compact `Qwen2.5-0.5B-Instruct` (single-GPU budget) |
| **Retriever Scope** | Single-turn `BM25` only | `BM25` + Zero-Shot/LoRA Dense (`mE5`) + `RRF` + `bge-reranker-v2-m3` |
| **Ablation Controls** | `Original query` vs. `T+E` / `E+T` (`Doc only` vs. `Q + doc`) | Adds explicit `translate_only` and `pseudo_only` controls |
| **Query Setting** | Single-turn (`CLIRMatrix` & `mMARCO`) | Single-turn (`mMARCO`, 36 pairs) + Multi-turn (`CL-mMARCO`) |

### 3.5 Second-Stage Re-Ranking & Significance Testing
- **Cross-Encoder (`BAAI/bge-reranker-v2-m3`):** Re-scored the top-50 `dense-ft` passages across 6 representative directions (`en→en`, `hi→en`, `fr→en`, `ru→en`, `ar→en`, `es→fr`; 100 queries each, 600 query-items total).
- **Statistical Verification:** Ran 10,000-resample paired bootstrap tests (95% confidence intervals and two-sided $p$-values) on dense fine-tuning, conversational reformulation, and cross-encoder re-ranking.

---

## 4. What We Have Achieved

### 4.1 Single-Turn Retrieval across All 36 Language Pairs
Dense multilingual representations close most of the cross-lingual lexical barrier, delivering a **9.9× jump in cross-lingual Recall@10** over BM25 (`0.629` vs. `0.064`). Across all 36 pairs, `87.7%` of BM25 queries return zero relevant passages in the top-10 (`93.6%` on cross-lingual pairs), compared to `33.6%` overall (`37.1%` cross-lingual) for zero-shot dense retrieval.

| System | Mono MRR@10 | Cross MRR@10 | Mono Recall@10 | Cross Recall@10 | Overall MRR@10 / R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BM25** | 0.280 | 0.037 | 0.421 | 0.064 | 0.078 / 0.123 |
| **Dense (`mE5`, zero-shot)** | **0.636** | **0.446** | **0.837** | **0.629** | **0.478 / 0.664** |
| **Dense (`mE5`, LoRA-ft)** | 0.560 | 0.422 | 0.779 | 0.622 | 0.445 / 0.649 |
| **Hybrid (`RRF`, BM25 + dense-ft)** | 0.454 | 0.318 | 0.723 | 0.579 | 0.340 / 0.603 |

**Key findings:**
- **Script distance drives cross-lingual difficulty:** Same-script European pairs (`en↔es↔fr`) score `0.59–0.63` MRR@10 zero-shot, whereas cross-script pairs `ar→hi` (`0.332`) and `hi→ar` (`0.338`) are the hardest—directly mirroring the cross-script disparity highlighted in [`arXiv:2511.19325v1`](2511.19325v1.pdf).
- **Supervised LoRA fine-tuning slightly hurt generalization:** On 16,200 cross-lingual query-pair evaluations, `dense-ft` scored `-0.0067` Recall@10 below `dense-zs` (`p = 0.026`), because training on 510 pairs inside the shared 300k sub-corpus over-adapted weights to the training slice after step 125 (consistent with the reference paper's RQ4 finding on distribution mismatch).
- **Naive RRF fusion injects lexical noise:** When BM25 produces near-random rankings on cross-script pairs (e.g., `hi→ar`), fusing it uniformly with dense retrieval drags MRR@10 down (`0.338` zero-shot dense vs. `0.167` hybrid).

### 4.2 Conversational CLIR (`CL-mMARCO` & Setups A–D)
Evaluated over the **70 test sessions** (`41` cross-lingual, `29` monolingual) using `dense-ft`:

| Reformulator | Intrinsic `Token-F1` | Intrinsic `Script Match` | Cross-Lingual `R@10` / `MRR@10` | Monolingual `R@10` / `MRR@10` |
| :--- | :---: | :---: | :---: | :---: |
| **`R0_raw`** (Setups A & C) | 0.006 | 0.443 | 0.000 / 0.000 | 0.000 / 0.000 |
| **`R1_concat`** (Setups B & D) | 0.344 | 0.443 | **0.976 / 0.941** | **0.897 / 0.796** |
| **`R2_llm`** (`Qwen2.5-0.5B`) | 0.236 | **0.943** | 0.415 / 0.329 | 0.483 / 0.287 |
| **`R3_mt5`** (`mT5-small` LoRA) | 0.097 | 0.443 | 0.049 / 0.020 | 0.069 / 0.052 |
| **`oracle_gold`** (seed query) | 1.000 | 1.000 | 0.537 / 0.433 | 0.690 / 0.475 |

**Key findings:**
- **Raw follow-ups fail completely (`0.000`):** Context-dependent follow-ups are unanswerable in isolation in both monolingual (Setup A) and cross-lingual (Setup C) sessions.
- **History concatenation (`R1_concat`) achieves near-ceiling retrieval (`0.976` cross-lingual R@10):** Improving over `R0_raw` by `+0.9756` (`p < 0.001`), `R1` even surpasses `oracle_gold` (`0.537`) because concatenating the code-switched system turn carries target-language passage vocabulary directly into the multilingual dense encoder.
- **Intrinsic rewrite fidelity $\neq$ retrieval performance:** `R2_llm` achieves the highest language faithfulness (`0.943` script match) and produces clean queries, yet loses key anchor terms when paraphrasing at 0.5B scale (`0.415` R@10); `R3_mt5` overfits/hallucinates on only 210 training sessions.

### 4.3 Generative Query Expansion Ablation (Reference Paper Reproduction)
Evaluated across **200 round-robin queries** on the English BM25 index:

| Condition | Recall@10 | MRR@10 | Recall@50 | MRR@50 |
| :--- | :---: | :---: | :---: | :---: |
| **`original_query`** | 0.135 | 0.083 | 0.195 | 0.087 |
| **`translate_only`** | **0.205** | **0.121** | **0.290** | **0.126** |
| **`E+T_concat`** (expand $\rightarrow$ translate) | 0.175 | 0.094 | **0.290** | 0.098 |
| **`T+E_concat`** (translate $\rightarrow$ expand) | 0.115 | 0.045 | 0.220 | 0.050 |
| **`pseudo_only`** | 0.075 | 0.027 | 0.170 | 0.032 |

**Key findings:**
- **Ordering hypothesis confirmed:** `E+T_concat` (`0.175` R@10) clearly beats `T+E_concat` (`0.115` R@10), confirming [`arXiv:2511.19325v1`](2511.19325v1.pdf) and Ballesteros & Croft: expanding in the source language before translation prevents early translation errors from propagating into the pseudo-document.
- **Weakest lexical baselines benefit most:** Under `E+T_concat`, Russian jumps from `0.000` to `0.273` Recall@10, Spanish rises from `0.088` to `0.206`, and French rises from `0.152` to `0.273`, while already-English queries degrade (`0.441` $\rightarrow$ `0.206`) and non-Latin distant scripts (`ar`, `hi`) receive little signal from a 0.5B model.
- **Model-scale threshold revealed by our control:** Unlike the reference paper's 8B–12B generators, a 0.5B generator's pseudo-documents are noisier than clean translation alone (`translate_only` `0.205` > `E+T_concat` `0.175`).

### 4.4 Cross-Encoder Re-Ranking & Statistical Significance
Re-ranking the top-50 `dense-ft` candidates with `BAAI/bge-reranker-v2-m3` delivers the **largest single-stage precision boost** across every tested language pair (100 queries per pair):

| Language Pair | `dense-ft` R@10 | `+rerank` R@10 | `dense-ft` MRR@10 | `+rerank` MRR@10 |
| :--- | :---: | :---: | :---: | :---: |
| **`en → en`** | 0.875 | **0.935** (`+0.060`) | 0.642 | **0.708** (`+0.066`) |
| **`fr → en`** | 0.740 | **0.830** (`+0.090`) | 0.526 | **0.584** (`+0.058`) |
| **`es → fr`** | 0.690 | **0.755** (`+0.065`) | 0.479 | **0.552** (`+0.073`) |
| **`ru → en`** | 0.660 | **0.790** (`+0.130`) | 0.419 | **0.542** (`+0.123`) |
| **`hi → en`** | 0.590 | **0.670** (`+0.080`) | 0.366 | **0.462** (`+0.096`) |
| **`ar → en`** | 0.505 | **0.625** (`+0.120`) | 0.316 | **0.456** (`+0.140`) |

**Paired Bootstrap Summary (`10,000` resamples):**

| Comparison | Sample Size ($n$) | $\Delta$ Recall@10 | 95% CI | $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| `dense-ft` vs. `dense-zs` (cross-lingual) | 16,200 | $-0.0067$ | $[-0.0125,\ -0.0008]$ | `0.026` |
| `R1_concat` vs. `R0_raw` (cross-lingual sessions) | 41 | **$+0.9756$** | $[0.9268,\ 1.0000]$ | `< 0.001` |
| `dense+rerank` vs. `dense` (all 6 pairs) | 600 | **$+0.0908$** | $[0.0625,\ 0.1192]$ | `< 0.001` |

---

## 5. Repository Structure & Limitations

```text
.
├── notebook.ipynb                   # Complete 40-stage instrumented pipeline (all cell outputs preserved)
├── 2511.19325v1.pdf                          # Reference research paper (Macmillan-Scott et al., arXiv:2511.19325v1)
├── report/
│   ├── main.tex                              # LaTeX report source
│   ├── report.pdf                            # Compiled final project report
│   ├── heatmap_mrr10.png                     # 6x6 zero-shot dense MRR@10 heatmap
│   ├── setups_abcd.png                       # Experimental Setups A–D comparison
│   ├── reformers_cross.png                   # Cross-lingual reformulators R0–R3 vs. oracle
│   └── dense_ft_curves.png                   # InfoNCE loss and probe MRR@10 curves
└── run_artifacts_20261201_043445_final/      # Archived outputs from run 20261201_043445
    ├── artifacts/
    │   ├── results/                          # 14 CSV/JSON result tables (master, bm25, reform, expansion, rerank, significance)
    │   ├── runs/                             # 144 TREC run files (36 pairs x 4 first-stage systems)
    │   ├── models/                           # Saved PEFT LoRA adapters (dense_lora, mt5_lora)
    │   ├── indexes/                          # Encoded query embeddings (queries_zs.npz, queries_ft.npz)
    │   └── plots/                            # Generated result plots
    ├── data/work/                            # CL-mMARCO sessions, data cards, query sets, expansions, R2 rewrites
    └── logs/                                 # Full timestamped execution logs
```

**Scope & Limitations:**
- Corpora are stride-12 sampled (`736,819` passages/language) and dense indexing operates over a shared `300k`-PID sub-corpus to fit all six language matrices on one GPU.
- `CL-mMARCO` is synthetic (`251` LLM-generated + `349` template-fallback sessions) and validated programmatically rather than by human annotators.
- Query expansion and rewriting use `0.5B`-parameter models (`Qwen2.5-0.5B-Instruct`, `mt5-small`), which confirms ordering effects (`E+T > T+E`) but trails pure translation (`translate_only`) where larger 8B–12B models excel.
