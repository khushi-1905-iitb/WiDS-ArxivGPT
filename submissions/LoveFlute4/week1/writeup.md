# Week 1 Write-up: Embeddings

## What does "close" mean for two embeddings?

Two embeddings being close does not mean the model actually "understands" their meaning. We are working under the assumption that the text is clear, literal, and direct—and that if we train a model to put texts that appear in similar contexts (or contrastive pairs like titles and abstracts) near each other in ℝ³⁸⁴, then small angle on the unit sphere becomes a good enough heuristic for meaning.

Individual coordinates carry no meaning on their own (`v[17]` is not "catness") because dot products are rotationally invariant—just like in semiotics, a concept is defined only by differentiation from what it is *not*. That also means the raw cosine score is misleading without knowing the background distribution: across random arXiv pairs in this 20k subset, the mean cosine is `0.084` and the 99th percentile is `0.434`. So "close" really means standing out in the upper tail (`0.50+`) relative to the rest of the corpus, not hitting `0.95`.

One direct consequence of this setup is that embeddings encode *topic neighborhood*, not truth value or polarity: a statement `p` and its negation `¬p` (or sarcasm vs. literal text) share the exact same surrounding contexts, so gradient descent pulls them close together anyway.

## One query that worked well, and one that failed (and why)

**Worked well — `"Rapid Locomotion for a Quadruped"` (and `"Model Predictive Control"`):**
Specific, literal queries land cleanly in the right cluster. `"Rapid Locomotion for a Quadruped"` returned 3/3 `cs.RO` legged/quadruped robotics papers (`0.49`–`0.52`, including *Adapting Flat-Terrain Skills for Complex Quadruped Mobility*), and `"Model Predictive Control"` returned 3/3 MPC control papers (`0.57`–`0.58`). Even a query I assumed was outside the dataset—`"Institutional Design"`—picked up an `econ.TH` paper on institutional choice rules (`0.4139`).

**Failed — `"Rapid Locimotion wuadruped"` (plus generic / negation queries):**
Just two 1-letter keyboard typos dropped the cosine similarity against `"Rapid Locomotion for a Quadruped"` down to `0.3439`, and the top hits turned into complete garbage: a pediatric salivary-gland case report (`q-bio.TO`, `0.2918`) and high-energy particle physics (`hep-ph`, `0.2103`).

The reason sits right in Stage 1 (WordPiece tokenization): WordPiece splits text by greedy exact prefix matching against its 30,522-piece vocabulary, not by spelling or edit distance. Changing one letter shattered `'loco'` into `'lo' + '##ci'` and `'quad'` into `'wu' + '##ad'`, routing Stage 2 to totally unrelated rows of `W_tok`—and on a 3-word query, there is no surrounding context for self-attention to rescue it.

Two other clean failure modes showed up in testing:
- **Overly broad query (`"Computer Science"`):** instead of CS research papers, it returned CS-education and curriculum meta-papers (`cs.CY`, `0.38`–`0.50`), because broad field names match papers *talking about* the field.
- **Negation (`"reinforcement learning without a reward function"`):** returned standard reward-based RL papers (`0.52`–`0.59`), ignoring `"without"` for the `p` vs. `¬p` reason above.

---

## Handwritten Study Notes (Pages 1–7)

Worked through the underlying math on paper first (one-hot → Word2Vec softmax gradient derivation → `all-MiniLM-L6-v2` WordPiece, positional lookup, Multi-Head Self-Attention, MLP, distillation/contrastive training, and PCA vs. UMAP):

| Page | Topics |
|---|---|
| [Page 1](notes/page_01.jpg) | 5-step roadmap, One-hot vectors, Dense embedding matrix `W` |
| [Page 2](notes/page_02.jpg) | Distributional Hypothesis, Word2Vec Skip-Gram softmax objective |
| [Page 3](notes/page_03.jpg) | Weight init, rotational invariance, semiotics, GloVe & `v·v` vs. `v·u` |
| [Page 4](notes/page_04.jpg) | Step-by-step derivation of `∂L/∂v_c` & start of `all-MiniLM-L6-v2` Stages 1–2 |
| [Page 5](notes/page_05.jpg) | Stage 3: Transformer layer mapping, `Q/K/V`, scaled dot-product attention |
| [Page 6](notes/page_06.jpg) | Multi-head concat + `W_O`, Residual + LayerNorm, MLP, `Q/K/V` intuition |
| [Page 7](notes/page_07.jpg) | How the 22.7M parameters are trained (distillation + contrastive), UMAP vs. PCA |
