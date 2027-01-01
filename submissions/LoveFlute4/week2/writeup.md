# Week 2 Write-up: Brute-Force Nearest-Neighbour Search

## How did the time change as $N$ grew? Is it linear?

Mathematically, brute-force search does $O(Nd)$ work (`2 × N × 384` FLOPs and `4 × N × 384` bytes of `float32` data read per query), so on paper doubling $N$ should double query time. On real hardware (AMD Ryzen 7 170, 8 cores, `4 MiB` aggregate L2, `16 MiB` shared L3), single-query `exact_search(db, q, k=5)` was **not globally linear across `2k → 20k`**:

| $N$ | Matrix size (`D`) | Single-query `exact_search` | Batched `exact_search_batch` (100q) | Single-query implied BW |
|---:|---:|---:|---:|---:|
| 2,000 | 2.93 MiB | 0.057 ms | 0.010 ms | 53.7 GB/s |
| 5,000 | 7.32 MiB | 0.093 ms | 0.035 ms | 82.5 GB/s |
| 10,000 | 14.65 MiB | 0.206 ms | 0.067 ms | 74.5 GB/s |
| 20,000 | 29.30 MiB | **1.572 ms** | **0.158 ms** | **19.5 GB/s** |

- **Inside one memory tier, scaling is roughly linear:** between `5k` and `10k` (both fitting inside the `16 MiB` L3 cache), time per 1,000 rows stayed almost flat (`18.6 → 20.6 µs/1k rows`). A finer sweep (`500 → 20,000`) likewise shows a flat DRAM plateau once past L3 (`12.5k → 20k` stays locked at `~19–22 GB/s`).
- **Across the `16 MiB` L3 boundary (`~10,922` papers), latency bends sharply upward:** going from `10k` (`14.65 MiB`) to `20k` (`29.30 MiB`) doubled $N$ but jumped single-query latency **7.6×** (`0.206 → 1.572 ms`). Once `D` exceeds `16 MiB`, each query evicts earlier rows from L3 before the next query starts (**cache thrashing**), forcing every query to stream all `30.72 MB` fresh from main DRAM instead of on-die SRAM.
- **Batched `exact_search_batch` (`queries @ db.T`, 100 queries) stayed linear right past the L3 cliff** (`0.010 → 0.035 → 0.067 → 0.158 ms/query`, **9.9× faster** per query at `20k`), because BLAS tiles `D` into L1/L2 cache and reuses every loaded chunk across all 100 queries.

## Which part of your code is the bottleneck?

Measured inside the same benchmark loop at $N = 20{,}000, k = 5$:

| Component | Time / query | Share of `exact_search` |
|---|---:|---:|
| **Step 1: `db @ q` (BLAS GEMV)** | **2.323 ms** | **95.3%** |
| **Step 2: `np.argpartition` + sort top-5** | **0.103 ms** | **4.2%** |
| *Alternative Step 2: full `np.argsort(scores)`* | *0.349 ms* | *(3.4× slower than `argpartition`)* |
| *Alternative Step 1: `(db * q).sum(axis=1)`* | *6.335 ms* | *(2.7× slower than BLAS `db @ q`)* |

**`db @ q` is overwhelmingly the bottleneck (95.3% of runtime)** — and specifically, **DRAM memory bandwidth**, not CPU arithmetic:

- `D` is `384×` larger than the `scores` vector (`29.30 MiB` in DRAM vs. `78 KiB` fitting comfortably inside a single core's `512 KiB` L2 cache), so top-$k$ selection via $O(N)$ `argpartition` is negligible (`4.2%`).
- Single-query `db @ q` (GEMV) performs `15.36M` FLOPs while reading `30.72 MB` of `D`, giving an arithmetic intensity of **`0.5 FLOP/byte`** — far below the CPU's compute-to-bandwidth balance point. Direct hardware performance counters (`perf stat` on 640 queries) confirmed this: GEMV logged **268.4M cache misses** (`54.5%` miss rate) and **`0.35` IPC** (cores stalled waiting on DRAM), whereas batching the exact same 640 queries into `Q = 64` GEMM blocks cut cache misses **12.6×** (to `21.4M`, `11.0%` miss rate) and raised IPC to `1.01`.
- Because a single live user query cannot be batched with 99 others, the only real lever left at larger $N$ is **reading fewer rows of `D`** — which directly motivates clustering and probing a subset of clusters in Week 3 (IVF).

---

## Handwritten Study Notes (Pages 1–6)

Worked through the hardware and memory-hierarchy mechanics on paper before benchmarking (SRAM vs. DRAM, row-major 64-byte cache lines, L3 cache thrashing, FMA/AVX2 SIMD, Roofline arithmetic intensity, and GEMV vs. batched GEMM):

| Page | Topics |
|---|---|
| [Page 1](notes/page_01.jpg) | SRAM (L1/L2/L3 caches) vs. DRAM (main RAM), cycle & latency ladder |
| [Page 2](notes/page_02.jpg) | Row-major byte addresses in `D`, 64-byte cache lines (24 lines/paper), hardware prefetcher |
| [Page 3](notes/page_03.jpg) | `N = 5k` (in L3) vs. `N = 20k` (L3 cache thrashing), FMA & 256-bit AVX2 SIMD registers |
| [Page 4](notes/page_04.jpg) | AVX2 FMA math (`16 FLOPs/instr`, `48` steps/paper, `512 GFLOP/s` → `30 µs` compute floor) |
| [Page 5](notes/page_05.jpg) | RAM bandwidth (`~40 GB/s` → `770 µs` memory floor), `0.5 < 12.5 FLOP/B` memory-bandwidth bound |
| [Page 6](notes/page_06.jpg) | Batched GEMM (`Q @ D.T`) cache tiling (`39.5 > 12.5 FLOP/B` compute bound) & bridge to Week 3 |
