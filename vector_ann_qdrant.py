import time
import numpy as np
import faiss
from qdrant_client import QdrantClient, models

# ==============================================================================
# 1. ANN & HNSW EXPLANATION (5 LINES)
# ==============================================================================
print("""=== ANN & HNSW (5 Lines) ===
1. Approximate Nearest Neighbor (ANN) trades a tiny fraction of exact accuracy for massive speed gains on high-dimensional vectors.
2. Unlike flat brute-force search (O(N)), ANN skips distant regions of vector space so query latency stays sub-millisecond at scale.
3. HNSW (Hierarchical Navigable Small World) builds a multi-layer proximity graph where top layers hold long-range links and bottom layers hold fine local links.
4. Search starts at the sparse top layer to jump near the target region, then greedily descends to the dense bottom layer for exact neighborhood refinement.
5. Key tuning parameters are M (max edges per node) and ef_search (candidate queue size), balancing memory, build speed, and recall.
""")

# ==============================================================================
# 2. FAISS EXPERIMENT: EXACT (FlatL2) vs HNSW ON 50,000 VECTORS (384-D)
# ==============================================================================
rng = np.random.default_rng(42)
xb = rng.random((50000, 384), dtype="float32")
xq = rng.random((100, 384), dtype="float32")

exact = faiss.IndexFlatL2(384)
exact.add(xb)
t0 = time.perf_counter()
_, I_exact = exact.search(xq, 10)
t_exact = (time.perf_counter() - t0) * 1000

hnsw = faiss.IndexHNSWFlat(384, 32)
hnsw.hnsw.efSearch = 64
hnsw.add(xb)
t0 = time.perf_counter()
_, I_hnsw = hnsw.search(xq, 10)
t_hnsw = (time.perf_counter() - t0) * 1000

recall_10 = np.mean([len(set(I_exact[i]) & set(I_hnsw[i])) / 10.0 for i in range(len(xq))])
print(f"Exact: {t_exact:.1f} ms | HNSW: {t_hnsw:.1f} ms, recall@10 {recall_10:.2f}\n")

# ==============================================================================
# 3. QDRANT STORAGE, HNSW INDEX STATUS, FILTERS, RE-UPSERT & DELETION
# ==============================================================================
client = QdrantClient(":memory:")
COL = "company_chunks"

# Create collection with indexing disabled initially (to show before/after HNSW index)
client.create_collection(
    collection_name=COL,
    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
    hnsw_config=models.HnswConfigDiff(m=0)  # HNSW disabled before indexing
)

samples = [
    (1, "leave.pdf", "PDF", 1, "Annual leave is 20 days per year."),
    (2, "leave.pdf", "PDF", 4, "Carry forward up to 5 unused leave days."),
    (3, "security.pdf", "PDF", 2, "Passwords must be 14 characters long."),
    (4, "security.pdf", "PDF", 3, "Rotate API keys every 90 days in Vault."),
    (5, "policy.pdf", "PDF", 5, "Report lost laptops within 2 hours."),
    (6, "hr.docx", "DOCX", 1, "Work from home allowed 3 days weekly."),
    (7, "hr.docx", "DOCX", 3, "Notice period is 60 days for engineers."),
    (8, "notes.txt", "TXT", 1, "Release v2.4 adds cosine search."),
]
points = [models.PointStruct(id=i, vector=rng.random(384).tolist(), payload={"source": s, "doc_type": dt, "page": pg, "text": tx}) for i, s, dt, pg, tx in samples]
client.upsert(collection_name=COL, points=points)

info_before = client.get_collection(COL)
print(f"Index Status BEFORE -> status: {info_before.status}, HNSW m: {info_before.config.hnsw_config.m}, points: {info_before.points_count}")

# Enable HNSW Index (m=16, ef_construct=100)
client.update_collection(collection_name=COL, hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100))
info_after = client.get_collection(COL)
print(f"Index Status AFTER  -> status: {info_after.status}, HNSW m: {info_after.config.hnsw_config.m}, points: {info_after.points_count}\n")

# Filtered searches: (1) doc_type == PDF, (2) doc_type == PDF AND page >= 3
q_vec = rng.random(384).tolist()
pdf_hits = client.query_points(COL, query=q_vec, query_filter=models.Filter(must=[models.FieldCondition(key="doc_type", match=models.MatchValue(value="PDF"))]), limit=10).points
page3_hits = client.query_points(COL, query=q_vec, query_filter=models.Filter(must=[
    models.FieldCondition(key="doc_type", match=models.MatchValue(value="PDF")),
    models.FieldCondition(key="page", range=models.Range(gte=3))
]), limit=10).points
print(f"Filtered search (doc_type=PDF): {len(pdf_hits)} results")
print(f"Filtered search (doc_type=PDF & page>=3): {len(page3_hits)} results")

# Re-upsert same points -> count stays 8 (idempotent)
client.upsert(collection_name=COL, points=points)
print(f"Count after re-upsert: {client.count(COL).count}")

# Delete all chunks from one source ('leave.pdf') by filter
client.delete(collection_name=COL, points_selector=models.FilterSelector(filter=models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value="leave.pdf"))])))
print(f"Count after deleting 'leave.pdf': {client.count(COL).count}")
