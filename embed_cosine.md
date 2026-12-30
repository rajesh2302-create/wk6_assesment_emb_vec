Manual vs Sklearn Cosine Tests:
[1, 2, 3] vs [2, 4, 6] -> 1.0 (sk:1.0) | [1, 0] vs [0, 1] -> 0.0 (sk:0.0) | [1, 0] vs [-1, 0] -> -1.0 (sk:-1.0)

Similarity Matrix (10x10 rounded to 2 decimals):
[[ 1.    0.58 -0.03  0.03 -0.04 -0.07  0.06  0.09 -0.02  0.03]
 [ 0.58  1.   -0.01 -0.02  0.03 -0.06  0.06  0.05 -0.07 -0.03]
 [-0.03 -0.01  1.    0.79  0.21  0.17  0.    0.04  0.16 -0.03]
 [ 0.03 -0.02  0.79  1.    0.22  0.16  0.02 -0.02  0.15 -0.08]
 [-0.04  0.03  0.21  0.22  1.    0.27  0.33 -0.03  0.17 -0.08]
 [-0.07 -0.06  0.17  0.16  0.27  1.   -0.02 -0.04  0.44  0.05]
 [ 0.06  0.06  0.    0.02  0.33 -0.02  1.    0.08 -0.09  0.01]
 [ 0.09  0.05  0.04 -0.02 -0.03 -0.04  0.08  1.   -0.    0.38]
 [-0.02 -0.07  0.16  0.15  0.17  0.44 -0.09 -0.    1.    0.06]
 [ 0.03 -0.03 -0.03 -0.08 -0.08  0.05  0.01  0.38  0.06  1.  ]]

Top 3 Most Similar Pairs:
  Score 0.788 | [2] 'Employees get 20 days of paid annual leave per year.' <-> [3] 'Staff are entitled to 20 paid vacation days annually.' | Common words: {'days', 'paid', '20'}
  Score 0.577 | [0] 'My canine companion enjoys chasing balls in the park.' <-> [1] 'A pet dog loves running after toys outdoors.' | Common words: NONE
  Score 0.441 | [5] 'Enable two-factor authentication on all company accounts.' <-> [8] 'How to reset your forgotten corporate email password.' | Common words: NONE

--- Use Case 1: Semantic Search (3 Queries) ---
  Q: 'vacation policy' -> Top Match (0.59): Staff are entitled to 20 paid vacation days annually.
  Q: 'protecting passwords and keys' -> Top Match (0.38): Rotate production API keys every 90 days for security.
  Q: 'how vector search works' -> Top Match (0.52): Vector databases store embeddings for semantic search.

--- Use Case 2: Duplicate Detection (Threshold >= 0.75) ---
  DUPLICATE (0.79): [2] & [3] -> 'Employees get 20 days of paid annual leave per year.' == 'Staff are entitled to 20 paid vacation days annually.'

--- Use Case 3: K-Means Clustering (3 Named Clusters) ---
  Cluster 0 (HR & Security Policies): ['Employees get 20 days of paid annual leave per year.', 'Staff are entitled to 20 paid vacation days annually.', 'Rotate production API keys every 90 days for security.', 'Enable two-factor authentication on all company accounts.', 'How to reset your forgotten corporate email password.']
  Cluster 1 (AI & Vector Tech): ['Python and FastAPI make building REST APIs very fast.', 'Vector databases store embeddings for semantic search.', 'K-Means groups similar text vectors into topic clusters.']
  Cluster 2 (Pets & Outdoors): ['My canine companion enjoys chasing balls in the park.', 'A pet dog loves running after toys outdoors.']

--- Local vs API Embedding Model ---
1. Choose a local model (e.g., all-MiniLM-L6-v2) when data privacy is strict, latency must stay low, or you want zero per-token API cost.
2. Local models run offline on CPU/GPU with predictable speed but generally have smaller dimensions (384) and slightly lower accuracy on complex domains.
3. Choose an API model (e.g., OpenAI text-embedding-3-small) when you need higher accuracy, larger context windows, and zero local GPU/RAM maintenance.
4. API models scale effortlessly for large workloads but introduce network latency, recurring usage costs, and external data transmission.