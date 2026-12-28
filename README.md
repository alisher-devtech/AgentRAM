# AgentRAM — From-Scratch AI Agent Memory Engine

An external memory and retrieval engine for AI agents built from scratch in Python using core Data Structures and Algorithms (DSA) — **no FAISS, Pinecone, or ChromaDB**.

Submitted to **Sir Nazeef ul Haq**, Department of Computer Science, **University of Engineering and Technology (UET), Lahore**.

---

## How AgentRAM Solves the Context Window Problem

AI models have a fixed context window, so storing an entire conversation or knowledge base inside every prompt wastes tokens and causes the model to forget older facts. You cannot enlarge a model's internal context window without modifying the model itself — instead, **AgentRAM extends it effectively via external memory (RAG)**:

```text
User Question
     │
     ▼
┌────────────────────────────────────┐
│  AgentRAM (External Memory Engine) │
│  • Stores up to N memories outside │
│    the LLM (0 tokens while idle)   │
│  • Retrieves only Top-K matches    │
│    (Brute Force / KD-Tree / LSH)   │
│  • Evicts lowest-importance item   │
│    via AVL Tree when full          │
└────────────────┬───────────────────┘
                 │  Only Top-K snippets (often 90%+ fewer tokens)
                 ▼
  LLM (Gemini / Groq / xAI Grok) — optional
                 │
                 ▼
          Answer (optionally saved back into AgentRAM)
```

---

## Quick Start

### 1. Run the Streamlit Dashboard
```powershell
.venv\Scripts\streamlit.exe run ui\app.py
```

Or activate your environment and install dependencies:
```powershell
pip install -r requirements.txt
streamlit run ui/app.py
```

### 2. Optional Live LLM Keys (Never Hardcoded)
The **AI Chat & Context Savings** tab works out of the box in **Offline Preview (No API)** mode. To generate live answers, pick a provider in the sidebar and paste your key (kept in session only), or set an environment variable before launching:

| Provider | Default Model | Environment Variable |
|---|---|---|
| Gemini | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` |
| Groq | `llama-3.1-8b-instant` | `GROQ_API_KEY` |
| xAI Grok | `grok-2-latest` | `XAI_API_KEY` |

### 3. Rebuild Embeddings or Benchmarks (Optional)
Precomputed SQuAD v1.1 embeddings (`data/embeddings.npz`) and benchmark outputs (`benchmark/results.json`, `benchmark/plots/*.png`) are already included. To regenerate them:
```powershell
.venv\Scripts\python.exe data\build_embeddings.py
.venv\Scripts\python.exe -m benchmark.run_benchmarks
```

---

## Project Structure

```text
Final_Project/
├── dsa/
│   ├── avl_tree.py          # Self-balancing AVL tree (O(log n) eviction by importance)
│   ├── circular_queue.py    # Fixed-capacity recent memories buffer
│   ├── linked_list.py       # Singly linked list (LSH buckets + reasoning timeline)
│   ├── stack.py             # Fixed-capacity stack (undo / backtrack)
│   └── sorting.py           # Quickselect, Merge Sort, Counting Sort
├── indexes/
│   ├── brute_force.py       # Exact scan + Quickselect + Merge Sort
│   ├── kd_tree.py           # Balanced median-split KD-Tree + exact backtracking search
│   └── lsh.py               # Random-hyperplane LSH + LinkedList collision chaining
├── memory/
│   ├── memory_manager.py    # Bounded memory, AVL eviction, undo rollback, query interface
│   ├── reasoning_history.py # LinkedList timeline + Stack undo
│   └── llm_client.py        # Gemini, Groq, xAI Grok, and Offline Preview + token estimator
├── data/
│   ├── build_embeddings.py  # One-time offline SQuAD v1.1 encoder (TF-IDF + TruncatedSVD)
│   ├── embeddings.npz       # Precomputed L2-normalized vectors (8D, 32D, 64D, 128D, 384D)
│   ├── metadata.json        # Stored passages + importance levels
│   ├── queries.json         # Held-out benchmark/demo queries
│   └── text_encoder.pkl     # Saved vectorizer + SVD encoder for live queries
├── benchmark/
│   ├── run_benchmarks.py    # Scaling N and D experiments (time, recall@5, memory)
│   ├── results.json         # Latest measured numbers
│   └── plots/               # Generated Matplotlib figures
└── ui/
    └── app.py               # 5-tab Streamlit interface
```

---

## Implementation Note on Embeddings

The initial proposal mentioned a small pre-trained sentence-transformer model. To avoid heavy PyTorch/HuggingFace dependencies and keep the system fast, lightweight, and fully offline-reproducible, `data/build_embeddings.py` uses **TF-IDF (`max_features=10000`) + `TruncatedSVD` (384D)** with L2 normalization (and slices prefixes for `8D, 32D, 64D, 128D`). Because the entire DSA engine (`dsa/`, `indexes/`, `memory/`) operates strictly on float vectors, the retrieval algorithms are completely decoupled from the encoder and work identically with sentence-transformer embeddings as well.

---

## Complexity Analysis

Let $n$ = number of stored memories, $d$ = vector dimensions, $k$ = top-k results, $T$ = LSH hash tables, $b$ = bits per hash, $C$ = candidate pool size returned by LSH, and $M = 10$ = number of importance levels.

| Structure / Operation | Time Complexity | Space Complexity | Role in AgentRAM |
|---|---|---|---|
| **Circular Queue** (`enqueue`, `dequeue`, `peekFront`) | $O(1)$ | $O(Q)$ | Holds the $Q$ most recent memories |
| **Stack** (`push`, `pop`, `peek`) | $O(1)$ | $O(S)$ | Undo / backtrack reasoning steps |
| **Linked List** (`insertAtHead`, `insertAtEnd`, `deleteFromStart`) | $O(1)$ | $O(n)$ | LSH bucket chains & reasoning timeline |
| **Linked List** (`findNode`, `deleteValue`) | $O(n)$ | $O(n)$ | Bucket deletion & undo timeline removal |
| **AVL Tree** (`insert`, `delete`, `findMin`, `popMin`) | $O(\log n)$ | $O(n)$ | Evicts lowest-importance memory using `(importance, id)` key |
| **Quickselect** | $O(n)$ avg, $O(n^2)$ worst | $O(n)$ | Selects top-$k$ without sorting all $n$ items |
| **Merge Sort** | $O(n \log n)$ | $O(n)$ | Ranks top-$k$ results and sorts coordinates during KD-Tree build |
| **Counting Sort** | $O(n + M)$ | $O(n + M)$ | Groups memories by importance level (`1..10`) |
| **Brute Force** (`build` / `search`) | $O(n)$ / $O(nd + n + k \log k)$ | $O(n)$ refs | Exact baseline (`Recall@k = 1.0`) |
| **KD-Tree** (`build` / `search`) | $O(n \log^2 n)$ / $O(\log n)$ low-$d$, $O(nd)$ high-$d$ | $O(n)$ nodes | Exact backtracking spatial index |
| **LSH** (`build` / `search`) | $O(nTbd)$ / $O(Tbd + Cd + C + k \log k)$ | $O(Tbd + nT)$ | Fast approximate retrieval via hash buckets |

---

## KD-Tree Build Recurrence Derivation

In `indexes/kd_tree.py`, `_buildTree()` partitions points by sorting along `axis = depth % d` using our custom `merge_sort()` ($O(n \log n)$), then recursively builds two balanced subtrees of size $\lfloor n/2 \rfloor$:

$$T(n) = 2T\!\left(\frac{n}{2}\right) + O(n \log n), \qquad T(1) = O(1)$$

Using the **Master Theorem** (extended Case 2) with $a = 2$, $b = 2$, $f(n) = \Theta(n \log^1 n)$:

- $n^{\log_b a} = n^{\log_2 2} = n^1 = n$
- Since $f(n) = \Theta\!\left(n^{\log_b a} \log^p n\right)$ with $p = 1$:

$$T(n) = \Theta\!\left(n^{\log_b a} \log^{p+1} n\right) = \Theta\!\left(n \log^2 n\right)$$

*(By contrast, using median-of-medians / linear-time selection at each split would reduce build time to $O(n \log n)$.)*

---

## Measured Benchmark Results

Configuration (`benchmark/results.json`): **SQuAD v1.1**, `k = 5`, `num_queries = 40`, LSH `num_tables = 12`, `num_bits = 8` (256 buckets/table). Memory measured via `tracemalloc` after warmup and `gc.collect()`.

### Scaling Number of Memories $N$ (at $D = 32$)

| $N$ | BF Time (ms) | KD Time (ms) | LSH Time (ms) | BF Recall@5 | KD Recall@5 | LSH Recall@5 | BF Mem (KB) | KD Mem (KB) | LSH Mem (KB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 0.81 | 2.09 | 0.16 | 1.00 | 1.00 | 0.34 | 31.0 | 91.0 | 259.6 |
| 500 | 1.60 | 3.31 | 0.41 | 1.00 | 1.00 | 0.30 | 72.7 | 212.2 | 621.6 |
| 1000 | 2.89 | 6.38 | 1.07 | 1.00 | 1.00 | 0.36 | 145.4 | 363.3 | 1206.2 |
| 2000 | 7.30 | 14.51 | 1.28 | 1.00 | 1.00 | 0.47 | 290.8 | 610.2 | 2352.8 |
| 3500 | 19.76 | 18.87 | 1.30 | 1.00 | 1.00 | 0.64 | 526.8 | 998.7 | 4051.2 |
| 5000 | 20.01 | 25.88 | 1.56 | 1.00 | 1.00 | 0.84 | 690.9 | 1315.1 | 5663.5 |

### Scaling Dimensions $D$ (at $N = 1500$)

| $D$ | BF Time (ms) | KD Time (ms) | LSH Time (ms) | KD Recall@5 | LSH Recall@5 | LSH Mem (KB) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3.84 | 2.19 | 0.99 | 1.00 | 0.75 | 1707.1 |
| 32 | 3.40 | 6.00 | 0.46 | 1.00 | 0.43 | 1808.4 |
| 64 | 4.60 | 5.01 | 0.35 | 1.00 | 0.31 | 1880.2 |
| 128 | 3.56 | 6.06 | 0.37 | 1.00 | 0.26 | 1944.0 |
| 384 | 7.81 | 5.03 | 0.35 | 1.00 | 0.10 | 2098.5 |

### Theory vs. Measured Observations
1. **Brute Force scales linearly in both time and memory:** From `N=200` to `N=5000` (25×), memory grew ~22.3× (`31.0 KB → 690.9 KB`) and query time grew ~24.8× (`0.81 ms → 20.01 ms`), matching $O(n)$.
2. **KD-Tree keeps `Recall@5 = 1.0` everywhere** because our implementation performs *exact* backtracking (`diff² < best[-1]`). Thus, the **curse of dimensionality appears in speed rather than recall**: it beats Brute Force at `D=8` (`2.19 ms` vs `3.84 ms`), but backtracking eliminates pruning gains at `D ≥ 32` (`6.00 ms` vs `3.40 ms` at `D=32`).
3. **LSH gives the biggest speedup but uses the most memory:** At `N=5000 (32D)`, LSH is **~12.8× faster** than Brute Force (`1.56 ms` vs `20.01 ms`) with `0.84` Recall@5, while consuming **~8.2× more memory** (`5663.5 KB` vs `690.9 KB`). Increasing $D$ shrinks collision probability, so Recall@5 drops sharply from `0.75` (`8D`) to `0.10` (`384D`).

---

## Recommendation Guide

| Scenario | Recommended Method | Why |
|---|---|---|
| Small memory store ($N \le 2000$) or exact answers required | **Brute Force (`Quickselect` + `Merge Sort`)** | Guaranteed `1.00` recall, simplest, lowest memory footprint |
| Low-dimensional vectors ($D \le 16$) needing exact results | **KD-Tree** | Effective branch pruning delivers faster exact search than Brute Force |
| Larger memory store where speed matters more than perfection | **LSH (`LinkedList` buckets)** | Orders-of-magnitude fewer distance checks; tune `num_tables` and `num_bits` for desired recall |
| High-dimensional embeddings ($D \ge 128$) at small/medium $N$ | **Brute Force** (or tuned LSH with more tables) | Standard KD-Tree loses pruning power; untuned LSH recall collapses |

---

## Generated Plots

- `benchmark/plots/time_vs_n.png` — Query Time vs Number of Memories (32D)
- `benchmark/plots/recall_vs_n.png` — Recall@5 vs Number of Memories (32D)
- `benchmark/plots/memory_vs_n.png` — Index Memory Usage vs Number of Memories (32D)
- `benchmark/plots/time_vs_dim.png` — Query Time vs Vector Dimensions (N=1500)
- `benchmark/plots/recall_vs_dim.png` — Recall@5 vs Vector Dimensions (N=1500)
