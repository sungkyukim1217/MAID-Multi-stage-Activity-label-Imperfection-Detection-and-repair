import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist


# ==========================================================================
# 1) Embed the activity labels with OpenAI embeddings
# ==========================================================================
def embed_labels(labels, client, model="text-embedding-3-small", batch_size=512):
    """Embed the labels -> (N, D) numpy array, L2-normalized so that cosine = dot product.
       `client` is the OpenAI instance returned by llm_call, reused as-is."""
    vecs = []
    for i in range(0, len(labels), batch_size):
        batch = labels[i:i + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        for d in sorted(resp.data, key=lambda x: x.index):    # restore the input order
            vecs.append(d.embedding)
    V = np.asarray(vecs, dtype=float)
    V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)   # cosine = dot product once normalized
    return V


# ==========================================================================
# 2) Agglomerative clustering on cosine distance (no fixed number of clusters; cut by threshold)
# ==========================================================================
def cluster_by_cosine(labels, V, distance_threshold):
    """Average-linkage hierarchical clustering on cosine distance (= 1 - similarity),
       with the dendrogram cut at distance_threshold.
       Lower threshold = tighter clusters (more of them), higher = looser (fewer).
       Returns: list of clusters (list[list[str]])."""
    n = len(labels)
    if n <= 1:
        return [[l] for l in labels]
    d = pdist(V, metric='cosine')                        # condensed cosine distance matrix
    Z = linkage(d, method='average')
    cids = fcluster(Z, t=distance_threshold, criterion='distance')
    groups = {}
    for lbl, c in zip(labels, cids):
        groups.setdefault(c, []).append(lbl)
    clusters = [sorted(v) for v in groups.values()]
    clusters.sort(key=lambda c: (-len(c), c[0]))         # largest cluster first (deterministic order)
    return clusters


# ==========================================================================
# Run: embed the activity labels -> hierarchical clustering on cosine distance
# ==========================================================================
def run_step1(llm, df, embed_model="text-embedding-3-small",
              distance_threshold=0.2, act_col='activity'):
    """Cluster the log's distinct activities by embedding them and cutting an average-linkage
       cosine dendrogram. Because a polluted variant contains its root verbatim, it is also
       semantically close to it, so every variant of one root lands in the same cluster.
       llm : the OpenAI client returned by llm_call (reused for the embeddings)
       Returns: list of clusters (list[list[str]]) - bundles of semantically close activities."""
    print(">>> Running Step 1 (embedding clustering of the activity labels)")
    labels = sorted({str(a) for a in df[act_col].dropna().tolist() if str(a).strip()})
    print(f"    - unique activities: {len(labels):,}")
    if not labels:
        return []
    V = embed_labels(labels, llm, model=embed_model)
    clusters = cluster_by_cosine(labels, V, distance_threshold=distance_threshold)
    print(f"    - clusters: {len(clusters):,}  |  largest: {max(len(c) for c in clusters):,}")
    return clusters
