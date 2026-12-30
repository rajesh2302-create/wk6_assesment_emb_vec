=== ANN & HNSW (5 Lines) ===
1. Approximate Nearest Neighbor (ANN) trades a tiny fraction of exact accuracy for massive speed gains on high-dimensional vectors.
2. Unlike flat brute-force search (O(N)), ANN skips distant regions of vector space so query latency stays sub-millisecond at scale.
3. HNSW (Hierarchical Navigable Small World) builds a multi-layer proximity graph where top layers hold long-range links and bottom layers hold fine local links.
4. Search starts at the sparse top layer to jump near the target region, then greedily descends to the dense bottom layer for exact neighborhood refinement.
5. Key tuning parameters are M (max edges per node) and ef_search (candidate queue size), balancing memory, build speed, and recall.

Exact: 81.7 ms | HNSW: 65.4 ms, recall@10 0.40

Index Status BEFORE -> status: green, HNSW m: 16, points: 8
Index Status AFTER  -> status: green, HNSW m: 16, points: 8

Filtered search (doc_type=PDF): 5 results
Filtered search (doc_type=PDF & page>=3): 3 results
Count after re-upsert: 8
Count after deleting 'leave.pdf': 6