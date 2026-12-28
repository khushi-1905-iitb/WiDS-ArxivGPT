# Week 2: Exact Nearest-Neighbour Search

## 1. Implementation
Implemented brute-force exact nearest-neighbour search using cosine similarity. Used NumPy's `argpartition` to efficiently identify the top-k candidates and sorted only those candidates to obtain the final results.

## 2. Batch Search
Implemented batch exact search to process multiple queries and verified that its results matched individual exact searches.

## 3. Benchmark Results

| Database Size | Average Query Time (ms) |
|---:|---:|
| 2,000 | 6.1675 |
| 5,000 | 13.6827 |
| 10,000 | 16.7320 |
| 20,000 | 51.6406 |

## 4. Observations
Query time generally increases with database size because exact search compares each query against every database embedding. The computational bottleneck is calculating similarity scores across the entire database. Repeated normalization of database embeddings for every query also introduces additional overhead. Pre-normalizing embeddings once could improve efficiency.

## 5. Ground Truth
Generated exact top-10 nearest-neighbour results for 200 query papers against the complete database of 20,000 embeddings. Saved the results in `ground_truth_top10.npy` and the corresponding query indices in `query_ids.npy`.
