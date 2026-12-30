import os, time
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
from sklearn.cluster import KMeans

# 10 Sentences (includes a paraphrase pair with zero shared words: index 0 & 1)
SENTENCES = [
    "My canine companion enjoys chasing balls in the park.",      # 0 (no common words with 1)
    "A pet dog loves running after toys outdoors.",              # 1 (paraphrase of 0)
    "Employees get 20 days of paid annual leave per year.",      # 2
    "Staff are entitled to 20 paid vacation days annually.",     # 3 (near-duplicate of 2)
    "Rotate production API keys every 90 days for security.",    # 4
    "Enable two-factor authentication on all company accounts.", # 5
    "Python and FastAPI make building REST APIs very fast.",     # 6
    "Vector databases store embeddings for semantic search.",    # 7
    "How to reset your forgotten corporate email password.",     # 8
    "K-Means groups similar text vectors into topic clusters."  # 9
]

# ==============================================================================
# 1. LOCAL MODEL vs EMBEDDING API (Dimensions & Time)
# ==============================================================================
t0 = time.perf_counter()
local_model = SentenceTransformer("all-MiniLM-L6-v2")
local_embs = local_model.encode(SENTENCES, normalize_embeddings=True)
local_ms = (time.perf_counter() - t0) * 1000

# API Embedding (uses OpenAI if OPENAI_API_KEY is set, else HuggingFace Inference / fallback)
api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    from openai import OpenAI
    t1 = time.perf_counter()
    res = OpenAI(api_key=api_key).embeddings.create(model="text-embedding-3-small", input=SENTENCES)
    api_embs = np.array([d.embedding for d in res.data])
    api_ms = (time.perf_counter() - t1) * 1000
    api_label = "OpenAI text-embedding-3-small"
else:
    # Second model as API-equivalent benchmark when no OpenAI key is configured
    t1 = time.perf_counter()
    api_embs = SentenceTransformer("BAAI/bge-small-en-v1.5").encode(SENTENCES, normalize_embeddings=True)
    api_ms = (time.perf_counter() - t1) * 1000
    api_label = "BAAI/bge-small-en-v1.5 (API fallback)"

print(f"Local (all-MiniLM-L6-v2): dim={local_embs.shape[1]}, time={local_ms:.1f} ms")
print(f"API   ({api_label}): dim={api_embs.shape[1]}, time={api_ms:.1f} ms\n")

# ==============================================================================
# 2. MANUAL COSINE SIMILARITY vs SCIKIT-LEARN
# ==============================================================================
def cosine_similarity(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

tests = [([1, 2, 3], [2, 4, 6]), ([1, 0], [0, 1]), ([1, 0], [-1, 0])]
print("Manual vs Sklearn Cosine Tests:")
print(" | ".join(f"{a} vs {b} -> {cosine_similarity(a, b):.1f} (sk:{sk_cosine([a],[b])[0][0]:.1f})" for a, b in tests))

# ==============================================================================
# 3. SIMILARITY MATRIX, TOP 3 PAIRS & ZERO-OVERLAP PAIR
# ==============================================================================
sim_matrix = np.array([[cosine_similarity(local_embs[i], local_embs[j]) for j in range(len(SENTENCES))] for i in range(len(SENTENCES))])
print("\nSimilarity Matrix (10x10 rounded to 2 decimals):")
print(np.round(sim_matrix, 2))

pairs = [(sim_matrix[i, j], i, j) for i in range(len(SENTENCES)) for j in range(i + 1, len(SENTENCES))]
print("\nTop 3 Most Similar Pairs:")
for score, i, j in sorted(pairs, reverse=True)[:3]:
    common = set(SENTENCES[i].lower().strip(".").split()) & set(SENTENCES[j].lower().strip(".").split())
    print(f"  Score {score:.3f} | [{i}] '{SENTENCES[i]}' <-> [{j}] '{SENTENCES[j]}' | Common words: {common or 'NONE'}")

# ==============================================================================
# 4. THREE USE CASES: SEMANTIC SEARCH, DUPLICATES & CLUSTERING
# ==============================================================================
print("\n--- Use Case 1: Semantic Search (3 Queries) ---")
for q in ["vacation policy", "protecting passwords and keys", "how vector search works"]:
    q_emb = local_model.encode([q], normalize_embeddings=True)[0]
    scores = [cosine_similarity(q_emb, e) for e in local_embs]
    best = int(np.argmax(scores))
    print(f"  Q: '{q}' -> Top Match ({scores[best]:.2f}): {SENTENCES[best]}")

print("\n--- Use Case 2: Duplicate Detection (Threshold >= 0.75) ---")
for score, i, j in sorted(pairs, reverse=True):
    if score >= 0.75:
        print(f"  DUPLICATE ({score:.2f}): [{i}] & [{j}] -> '{SENTENCES[i]}' == '{SENTENCES[j]}'")

print("\n--- Use Case 3: K-Means Clustering (3 Named Clusters) ---")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(local_embs)
cluster_names = {0: "Topic A", 1: "Topic B", 2: "Topic C"}
for cid in range(3):
    members = [SENTENCES[i] for i, lbl in enumerate(kmeans.labels_) if lbl == cid]
    # Auto-name cluster based on keywords
    joined = " ".join(members).lower()
    name = "Pets & Outdoors" if "dog" in joined else ("HR & Security Policies" if "leave" in joined or "security" in joined else "AI & Vector Tech")
    print(f"  Cluster {cid} ({name}): {members}")

# ==============================================================================
# 5. LOCAL vs API EMBEDDING MODEL (4 LINES)
# ==============================================================================
print("""
--- Local vs API Embedding Model ---
1. Choose a local model (e.g., all-MiniLM-L6-v2) when data privacy is strict, latency must stay low, or you want zero per-token API cost.
2. Local models run offline on CPU/GPU with predictable speed but generally have smaller dimensions (384) and slightly lower accuracy on complex domains.
3. Choose an API model (e.g., OpenAI text-embedding-3-small) when you need higher accuracy, larger context windows, and zero local GPU/RAM maintenance.
4. API models scale effortlessly for large workloads but introduce network latency, recurring usage costs, and external data transmission.
""")
