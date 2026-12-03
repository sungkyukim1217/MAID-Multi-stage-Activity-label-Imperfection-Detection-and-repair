import numpy as np


# ==========================================================================
# OpenAI embeddings (semantic vectors of the labels)
# ==========================================================================
def embed_labels(labels, client, model="text-embedding-3-small", batch_size=512):
    """Embed the labels -> L2-normalized vectors, so that cosine = dot product.
       `client` is the OpenAI instance returned by llm_call, reused as-is."""
    vecs = []
    for i in range(0, len(labels), batch_size):
        resp = client.embeddings.create(model=model, input=labels[i:i + batch_size])
        for d in sorted(resp.data, key=lambda x: x.index):
            vecs.append(d.embedding)
    V = np.asarray(vecs, dtype=float)
    V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    return V


# ==========================================================================
# Run: filter pairs by embedding cosine similarity (1 = identical; below threshold is dropped)
# ==========================================================================
def run_step2(llm, current_df, res_s1, threshold=0.35,
              act_col='activity', embed_model="text-embedding-3-small"):
    """Drop every pair of res_s1 (pair list) whose two activities have an embedding cosine
       similarity below the threshold. This removes pairs the clustering call grouped by thematic
       association rather than by identity of the denoted step.
       llm : the OpenAI client returned by llm_call (used for the embeddings)
       Returns: list[list[str]] - the surviving pairs"""
    print(">>> Running Step 2 (embedding similarity filter on candidate pairs)")
    labels = sorted(current_df[act_col].astype(str).unique())
    V = embed_labels(labels, llm, model=embed_model)
    idx = {a: i for i, a in enumerate(labels)}

    kept = []
    for a, b in res_s1:
        if a in idx and b in idx and float(V[idx[a]] @ V[idx[b]]) >= threshold:
            kept.append([a, b])
    print(f"    - pairs: {len(res_s1):,} -> {len(kept):,}  |  embedding sim >= {threshold}")
    return kept
