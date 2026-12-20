# Week 1 Write-Up

**Kasak Malhotra (`KasakGIT`)**

For Week 1, I loaded the 20,000 arXiv papers from `arxiv_20k.csv`, combined each paper's title and abstract, and turned them into 384-dimensional embeddings using `all-MiniLM-L6-v2`. I also wrote `cosine_similarity` from scratch in NumPy and checked it against `scikit-learn` (they matched up to `2.24e-08` for a single pair and `2.98e-07` across a 10×500 batch).

## What does "close" mean for two embeddings?

Each paper becomes a point (a vector of 384 numbers) in a high-dimensional space. Papers that talk about similar ideas end up pointing in roughly the same direction. We measure how close two vectors are using **cosine similarity**, which looks at the angle between them rather than their length:

$$\text{cosine\_similarity}(a, b) = \frac{a \cdot b}{\|a\| \, \|b\|}$$

A score close to `1` means the texts are about very similar topics, and a score near `0` means they're unrelated. Focusing on the angle works well here because a short query can still match a much longer abstract.

## One query that worked well

**Query:** *"deep learning segmentation of brain tumors in MRI scans"*

The top three papers were:
1. `[0.7403]` Comparative Evaluation of Traditional Methods and Deep Learning for Brain Glioma Imaging. Review Paper (`cs.CV cs.AI`)
2. `[0.7282]` Deep learning trends for focal brain pathology segmentation in MRI (`cs.CV`)
3. `[0.6994]` Multi-Decoder Networks with Multi-Denoising Inputs for Tumor Segmentation (`eess.IV cs.CV`)

This worked really well because the query is specific and unambiguous. Notice that it didn't just match exact words. It also picked up related terms like *glioma* and *focal brain pathology* because the model understands that they're closely connected to brain tumors.

## One query that failed (and why)

**Query:** *"image classification methods that do NOT use deep learning or neural networks"*

The top results included:
1. `[0.5464]` Weed Recognition using **Deep Learning** Techniques on Class-imbalanced Imagery (`cs.CV cs.AI`)
3. `[0.5051]` A comparative study between **vision transformers and CNNs** in digital pathology (`eess.IV cs.CV cs.LG`)

The search completely missed the "do NOT" part. Because the model squashes the whole sentence into one single vector, the strong topic words (*image classification*, *deep learning*, *neural networks*) dominate where that vector lands. It's a bit like being told "don't think of a pink elephant," where the main ideas still show up. Cosine similarity only checks which papers are close to those topics; it can't actually apply logic to exclude them. In later weeks, an LLM or a filter/reranker on top of vector search would be needed to handle queries like this properly.

## Quick look at the 2D plot

I projected 2,000 papers from the six biggest categories (`cs`, `math`, `cond-mat`, `astro-ph`, `hep-ph`, `quant-ph`) into 2D (`week1_embeddings_2d.png`). Even with PCA (which only keeps 11.9% of the variance), broad subjects start separating out. With t-SNE, the clusters are much clearer, with `astro-ph`, `hep-ph`, `cond-mat`, `math`, and `cs` forming distinct groups, and `quant-ph` sitting right between physics and math/CS, which makes sense given how much they overlap.
