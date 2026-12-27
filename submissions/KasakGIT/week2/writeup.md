# Week 2 Write-Up

**Kasak Malhotra (`KasakGIT`)**

This week I reused the 20,000 `all-MiniLM-L6-v2` embeddings from Week 1. First I normalised every vector to length 1 so cosine similarity is just a dot product (`db @ query`). Then I wrote `exact_search` using `np.argpartition` to grab the top-k without sorting all 20,000 scores, and checked it against Week 1's `most_similar` on the same 5 queries. Every top-5 index matched identically, with a max score difference of `1.19e-07`. I also wrote a batched version (`exact_search_batch`) that multiplies all queries at once (`queries @ db.T`), and it matched the single-query results too.

## How did query time change as N grew? Is it linear?

I timed 100 random queries at four database sizes (averaged over 5 repeats):

| N (papers) | Single-query (ms/query) | Batched Q=100 (ms/query) | Speedup |
| ---: | ---: | ---: | ---: |
| 2,000 | 0.083 | 0.031 | 2.6x |
| 5,000 | 0.178 | 0.059 | 3.0x |
| 10,000 | 0.395 | 0.120 | 3.3x |
| 20,000 | 2.167 | 0.203 | 10.7x |

Mostly yes. From 2k to 10k, the single-query time doubles almost exactly when N doubles (`0.083`, `0.178`, `0.395 ms`), which makes sense because brute-force search checks every single vector in the database (`O(N * 384)`). At 20k it jumped faster than 2x, which pulled the linear fit down slightly to `R^2 = 0.9134` (about `0.119 ms` per extra 1,000 papers). That jump happens because smaller slices fit better in CPU cache, while 20,000 rows (~30 MB) spills out and hits slower RAM more often. Batching 100 queries together kept things much flatter and dropped the 20k time to `0.203 ms` per query (10.7x faster), since the database matrix only gets read through cache once for the whole batch.

## Which part of the code is the bottleneck?

I timed each step separately at `N = 20,000` with `k = 10` (averaged over 2,000 queries):

- Dot product (`db @ q`): `0.8559 ms` (**87.4%**)
- `np.argpartition`: `0.1138 ms` (**11.6%**)
- Sorting just the top 10: `0.0098 ms` (**1.0%**)

Almost all the time goes into the dot product. Using `argpartition` kept finding the top 10 cheap, and sorting those 10 took basically zero time. So if we want faster search in Week 3, we have to cut down how many vectors we compare against (using k-means clusters / an IVF index) rather than trying to speed up the sorting step.

## Ground truth saved for Week 3

I picked 200 random papers from the dataset (`seed = 42`), ran exact search against all 20,000 papers, and saved `ground_truth_top10.npy` (`(200, 10)`) and `query_ids.npy` (`(200,)`). Every query matched itself at rank 0 with score `1.0000`, so these are ready to measure Recall@10 next week.
