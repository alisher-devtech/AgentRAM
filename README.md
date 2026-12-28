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
  LLM (Gemini) — optional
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

### 2. Optional Gemini API Key (Never Hardcoded)
The **AI Chat** tab works out of the box in **Offline Preview** mode. To generate live answers, paste your **Gemini API Key** in the sidebar (kept in session only), or set `GEMINI_API_KEY` before launching:

| Provider | Default Model | Environment Variable |
|---|---|---|
| Gemini | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` |

### 3. Rebuild Dataset or Benchmarks (Optional)
Precomputed official **UET Lahore** data (`data/uet_dataset.json`, `data/embeddings.npz`) and benchmark outputs (`benchmark/results.json`, `benchmark/plots/*.png`) are already included. To regenerate them:
```powershell
.venv\Scripts\python.exe data\build_uet_dataset.py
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
│   └── llm_client.py        # Gemini API + Offline Preview + token estimator
├── data/
│   ├── build_uet_dataset.py # Official UET Lahore crawler (uet.edu.pk subdomains + Wikipedia)
│   ├── uet_dataset.json     # 290 deduplicated official UET Lahore records
│   ├── embeddings.npz       # Precomputed L2-normalized vectors (8D, 32D, 64D, 128D, 289D)
│   ├── metadata.json        # Stored passages + importance levels
│   ├── queries.json         # 33 official UET Lahore FAQ questions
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

Configuration (`benchmark/results.json`): **Official UET Lahore (`uet.edu.pk` + Wikipedia)**, `N = 290`, `k = 5`, `num_queries = 33`, LSH `num_tables = 12`, `num_bits = 6`. Memory measured via `tracemalloc` after warmup and `gc.collect()`.

### Scaling Number of Memories $N$ (at $D = 32$)

| $N$ | BF Time (ms) | KD Time (ms) | LSH Time (ms) | BF Recall@5 | KD Recall@5 | LSH Recall@5 | BF Mem (KB) | KD Mem (KB) | LSH Mem (KB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.11 | 0.13 | 0.09 | 1.00 | 1.00 | 0.90 | 7.7 | 27.8 | 110.1 |
| 100 | 0.21 | 0.27 | 0.11 | 1.00 | 1.00 | 0.93 | 15.5 | 48.8 | 184.5 |
| 150 | 0.27 | 0.48 | 0.13 | 1.00 | 1.00 | 0.95 | 20.9 | 67.5 | 250.5 |
| 200 | 0.37 | 0.49 | 0.16 | 1.00 | 1.00 | 0.96 | 30.9 | 90.8 | 322.3 |
| 250 | 0.56 | 0.77 | 0.21 | 1.00 | 1.00 | 0.96 | 36.4 | 109.4 | 381.9 |
| 290 | 0.63 | 0.76 | 0.20 | 1.00 | 1.00 | 0.96 | 40.7 | 124.6 | 427.7 |

### Scaling Dimensions $D$ (at $N = 290$)

| $D$ | BF Time (ms) | KD Time (ms) | LSH Time (ms) | KD Recall@5 | LSH Recall@5 | LSH Mem (KB) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.54 | 0.52 | 0.41 | 1.00 | 1.00 | 368.1 |
| 32 | 0.65 | 0.86 | 0.24 | 1.00 | 0.96 | 427.7 |
| 64 | 0.57 | 1.37 | 0.21 | 1.00 | 0.87 | 443.5 |
| 128 | 0.62 | 1.03 | 0.19 | 1.00 | 0.69 | 467.0 |
| 289 | 0.72 | 0.83 | 0.16 | 1.00 | 0.50 | 515.2 |

### Theory vs. Measured Observations
1. **Brute Force scales linearly in both time and memory:** From `N=50` to `N=290` (~5.8×), memory grew ~5.3× (`7.7 KB → 40.7 KB`) and query time grew ~5.8× (`0.11 ms → 0.63 ms`), matching $O(n)$.
2. **KD-Tree keeps `Recall@5 = 1.0` everywhere** because our implementation performs *exact* backtracking (`diff² < best[-1]`). At `D=8` it edges out Brute Force (`0.52 ms` vs `0.54 ms`), while at higher $D$ backtracking reduces pruning gains.
3. **LSH gives the biggest speedup but uses the most memory:** At `N=290 (32D)`, LSH is **~3.1× faster** than Brute Force (`0.20 ms` vs `0.63 ms`) with `0.96` Recall@5, while consuming **~10.5× more memory** (`427.7 KB` vs `40.7 KB`). As $D$ grows, Recall@5 drops cleanly from `1.00` (`8D`) to `0.50` (`289D`).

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
