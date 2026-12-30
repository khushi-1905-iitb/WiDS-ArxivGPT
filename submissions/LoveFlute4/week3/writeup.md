# Week 3 Write-up: Your Own IVF Index

## 1. Clustering (`k = 141`) & Results Table

I implemented Lloyd's algorithm from scratch with `k-means++` seeding on all `20,000 × 384` `float32` embeddings (`k = 141 ≈ √20,000`) and cross-checked it against `sklearn.cluster.KMeans(n_init=1)`:

- **Custom Lloyd (NumPy + `k-means++`):** `4.641 s`, `42` iterations, inertia `12,354.45` (cluster sizes: min `63`, median `135`, max `301`, `2.12×` max/mean imbalance).
- **`sklearn.KMeans` (Cython/Elkan):** `0.656 s`, `43` iterations, inertia `12,345.90` (sizes `51–249`).
- Because averaging unit-norm embeddings produces centroids inside the unit sphere (measured $\|\mu_j\|_2 \in [0.394, 0.740]$), both assignment and query routing use exact squared L2 scoring via precomputed centroid norms: `2 * (centres @ query) - ||centres||²`.

Evaluated on Week 2's 200 queries (`query_ids.npy`) against `ground_truth_top10.npy` (single-query brute-force median baseline: **`1.8985 ms/query`**):

| `nprobe` | Recall@10 | Non-self Recall@9 | Avg Vectors Scanned | % of DB | Packed IVF (ms) | Naive Gather IVF (ms) | Speedup vs. BF (Packed) | Speedup vs. BF (Gather) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5825 | 0.5361 | 151.7 | 0.76% | 0.0439 | 0.0747 | 43.28× | 25.40× |
| 2 | 0.7285 | 0.6983 | 304.8 | 1.52% | 0.0662 | 0.1021 | 28.70× | 18.59× |
| 4 | 0.8850 | 0.8722 | 604.0 | 3.02% | 0.0847 | 0.1573 | 22.42× | 12.07× |
| **8** | **0.9495** | **0.9439** | **1,183.8** | **5.92%** | **0.1533** | **0.4733** | **12.38×** | **4.01×** |
| **16** | **0.9835** | **0.9817** | **2,319.4** | **11.60%** | **0.2660** | **1.5005** | **7.14×** | **1.27×** |
| 32 | 0.9950 | 0.9944 | 4,523.4 | 22.62% | 0.4899 | 2.2504 | 3.88× | 0.84× |
| **141** | **1.0000** | **1.0000** | **20,000.0** | **100.00%** | **1.9351** | **9.3279** | **0.98×** | **0.20×** |

*(Full CSV saved in [`week3_results.csv`](week3_results.csv); plot in [`week3_recall_vs_time.png`](week3_recall_vs_time.png).)*

**Sanity check (`nprobe = 141`):** Recall@10 is exactly **`1.0000`** (`2,000/2,000` neighbours recovered, matching brute force). Checking the score gap between rank-10 and rank-11 across all 200 queries gives `min = 0.000024 > 0`, confirming there are zero exact boundary ties that could cause tie-breaking drift.

*(Note on `Non-self Recall@9`: because Week 2's 200 queries are rows of `db` with self-match at rank 0, exact Voronoi routing always finds the query itself at `nprobe = 1`, giving `0.10` recall automatically. Excluding rank 0 drops `nprobe = 1` from `0.5825` to `0.5361`, while `nprobe >= 8` is essentially unaffected.)*

---

## 2. Which `nprobe` Would I Choose for an App, and Why?

For a live ArxivGPT search/RAG app at `k = 141` (using packed IVF), I would choose **`nprobe = 8`** as the default — or **`nprobe = 16`** if high citation completeness matters most:

- **`nprobe = 8` sits right at the knee of the curve:** it recovers **94.95% of the true top-10** (`94.39%` non-self) while scanning only **5.9% of the database** (`1,184` papers) in **`0.153 ms/query`** (**12.4× faster** than brute force). At ~0.15 ms, retrieval is three orders of magnitude faster than the LLM generation step in Week 5.
- **`nprobe = 16` is the natural high-recall tier:** doubling probes to `16` adds `+3.4%` recall (`94.95% → 98.35%`) for just `+0.11 ms` (`0.266 ms`, still **7.1× faster** than brute force).
- **Why not `nprobe <= 4` or `nprobe = 32`?** `nprobe = 1–4` (`58.3%–88.5%`) drops 1 to 4 relevant papers per top-10 result, which directly hurts RAG answer quality. Conversely, going from `16 → 32` doubles scanned vectors (`11.6% → 22.6%`) and nearly doubles latency (`0.266 → 0.490 ms`) for only `+1.15%` marginal recall.

---

## 3. One Thing That Surprised Me, and Why

**Naive IVF (`db[cand_ids] @ query`) was actually *slower* than brute force at `nprobe = 32` — even though it scanned only 22.6% of the vectors (`2.25 ms` vs. `1.90 ms`), and `4.9×` slower at `nprobe = 141` (`9.33 ms`).**

Continuing Week 2's hardware memory-hierarchy finding, the bottleneck wasn't floating-point math — it was **memory layout**:
- In NumPy, fancy indexing (`db[cand_ids]`) allocates a brand-new float32 matrix on every query (`~6.95 MB` at `nprobe = 32`), performs **random scattered reads** across the `29.3 MiB` `db` (breaking the hardware prefetcher), writes the gathered copy out to RAM, and then reads it back for BLAS `GEMV`. That copy-and-gather overhead costs more than a single sequential brute-force pass!
- Reordering `db` **once** at index build time (`8.07 ms`) into cluster-contiguous memory (`db_packed` + CSR `offsets`, matching FAISS `IndexIVFFlat`) turns every probed cluster into a **zero-copy sequential slice** `db_packed[s:e] @ query`. That single layout change sped up `nprobe = 16` by **5.6×** (`1.50 → 0.27 ms`) and kept the working set (`~1.8 MiB` at `nprobe = 8`) comfortably inside the `16 MiB` L3 cache cliff from Week 2.

---

## 4. Stretch Goal: `k = 50` vs. `k = 141` vs. `k = 300`

Testing `k ∈ {50, 141, 300}` (packed IVF, [`week3_stretch_k_comparison.png`](week3_stretch_k_comparison.png), [`week3_stretch_k_results.csv`](week3_stretch_k_results.csv)):

- **Yes, the required `nprobe` for a fixed recall changes markedly with `k`:** finer clusters introduce more cell boundaries, so hitting ~95% recall takes `nprobe ≈ 5` at `k = 50`, `nprobe = 8` at `k = 141` (`95.15%`, `0.162 ms`), and `nprobe ≈ 12` at `k = 300`.
- **At high recall (`97–99.5%`), `k = 300` beats both `k = 50` and `k = 141`:** at `nprobe = 32`, `k = 300` achieves **`99.40%` recall** while scanning only **`10.9%`** of the database (`2,182` vectors) in **`0.298 ms`**, compared to `k = 141` (`nprobe = 32`, `22.8%`, `0.511 ms`, `99.55%`) and `k = 50` (`nprobe = 12`, `24.1%`, `0.428 ms`, `99.55%`). This aligns with minimizing $C + \text{nprobe} \cdot N/C$: $C^* = \sqrt{N} = 141$ only optimizes `nprobe = 1`, whereas multi-probe search favors finer partitions (`k > √N`).

---

## Handwritten Study Notes (Pages 1–3)

Worked through the IVF index layout, optimal cluster-count derivation, and Lloyd–Max alternating minimization on paper:

| Page | Topics |
|---|---|
| [Page 1](notes/page_01.jpg) | IVF indexing, k-means shapes (`(141, 384)` & `(20000,)`), inverted list (many-to-one → one-to-many), `nprobe` trade-off |
| [Page 2](notes/page_02.jpg) | Recall@10, `nprobe = 141` sanity check, deriving $W_q(C) = C + \text{nprobe} \cdot \frac{N}{C} \implies C^* = \sqrt{\text{nprobe} \cdot N}$ |
| [Page 3](notes/page_03.jpg) | Complexity shift $O(\sqrt{N} \cdot d)$ vs. $O(N \cdot d)$, Lloyd–Max alternating steps (freeze $\mu_j$ / freeze $S_j$) & local minima |
