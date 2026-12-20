**What does "close" mean for two embeddings?**

"close" means that actual object the two embeddings encode are semantically similar. Say we are encoding images, two similar looking images (similar defined solely in terms of rgb pixel values for static embeddings) will have "close" embeddings. i.e. the vector point in somwhat the same direction.

**One query where search worked well, and one where it failed. Why?**

QUERY: Quantum computing and quantum algorithms worked well with top similarity of 0.74 while QUERY: Breathing exercises and meditation gave only similarity of 0.265.
A likely reason is that the dataset primarily consists of arXiv research papers, which has relatively limited coverage of practical wellness topics such as meditation and breathing exercises. 

another interesting observation: 
QUERY: Mathematical methods for solving differential equations
Its top similarity is only 0.5094, but the retrieved papers are reasonably relevant. Thus, similarity scores need not be an absolute measures of "similarity".