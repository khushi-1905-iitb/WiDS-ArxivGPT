# Week 3 Write-Up

**Kasak Malhotra (`KasakGIT`)**

This week I built an IVF (Inverted File) index from scratch using the 20,000 normalised `all-MiniLM-L6-v2` embeddings from Week 1 and evaluated it against the 200 ground truth queries saved in Week 2 (`ground_truth_top10.npy` and `query_ids.npy`).

I ran `sklearn`'s `KMeans` with `k = 141` clusters (about `sqrt(20000)`). Clustering took **3.30 seconds** and converged in **43 iterations**. None of the clusters were empty, and the cluster sizes were reasonably balanced: smallest had **51** papers, median was **140**, mean was **141.8**, and largest had **249**.

## Recall@10 vs. Query Time

Using the exact same 200 queries, I timed brute-force exact search first (**1.06 ms/query**, Recall@10 = `1.000`). Then I tested my `ivf_search` across `nprobe = 1, 2, 4, 8, 16, 32`, plus `141` as a sanity check (averaged over 10 repeats):

| nprobe | Recall@10 | Avg query time (ms) | Avg papers checked | % of DB searched | Speedup vs. exact |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5930 | 0.080 | 149.3 | 0.7% | 13.2x |
| 2 | 0.7720 | 0.115 | 300.7 | 1.5% | 9.2x |
| 4 | 0.8835 | 0.202 | 607.3 | 3.0% | 5.3x |
| 8 | 0.9535 | 0.479 | 1,201.7 | 6.0% | 2.2x |
| 16 | 0.9855 | 0.952 | 2,342.6 | 11.7% | 1.1x |
| 32 | 0.9970 | 1.916 | 4,591.8 | 23.0% | 0.55x |
| 141 (all) | 1.0000 | 6.328 | 20,000.0 | 100.0% | 0.17x |

As expected, checking more clusters smoothly increases Recall@10 while also increasing query time.

## Sanity check (`nprobe = 141`)

When I set `nprobe = 141`, the index searches every cluster in the database, so every single paper gets scored. It returned **Recall@10 = 1.0000**, matching Week 2's ground truth exactly with zero difference.

## Which `nprobe` would I pick for an app?

I would pick **`nprobe = 8`** for a real research-search app. It finds **95.4%** of the true top-10 neighbours while only searching **6.0%** of the database (around 1,202 papers), and it runs in **0.48 ms**, which is **2.2x faster** than brute-force exact search.

Going from `nprobe = 8` to `16` doubles the query time (from `0.48 ms` to `0.95 ms`) just to gain ~3% more recall. Going down to `nprobe = 4` is super fast (`0.20 ms`, 5.3x faster), which could also work if speed matters most, though it misses about 12% of the true top-10 neighbours. For a user-facing paper search tool, `nprobe = 8` hits the best balance between accuracy and speed.

## One thing that surprised me

What surprised me most was that **`nprobe = 32` was actually slower than brute-force exact search** (`1.92 ms` vs. `1.06 ms`), even though it only checked **23%** of the papers! And `nprobe = 141` took **6.33 ms**, almost **6x slower** than brute-force on the exact same 20,000 vectors.

The reason is how NumPy handles `db[cand_ids]`. Because the papers belonging to a cluster are scattered across random rows of `db`, doing `db[cand_ids]` allocates a brand-new temporary array and copies all those rows into it on every single query. Brute-force search just multiplies `db @ query` straight over one contiguous block in memory with zero copying. In production libraries like FAISS, each cluster's vectors are stored side by side in memory specifically to avoid that copying overhead, which keeps IVF much faster even at larger `nprobe` values.
