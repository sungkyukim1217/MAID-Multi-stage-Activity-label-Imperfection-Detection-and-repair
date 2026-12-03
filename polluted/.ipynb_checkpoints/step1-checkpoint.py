import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist


# ==========================================================================
# 1) OpenAI 임베딩으로 activity 라벨 벡터화
# ==========================================================================
def embed_labels(labels, client, model="text-embedding-3-small", batch_size=512):
    """OpenAI 임베딩으로 라벨들을 벡터화 → (N, D) numpy array (코사인용 L2 정규화).
       client 는 llm_call 이 돌려준 OpenAI 인스턴스를 그대로 재사용."""
    vecs = []
    for i in range(0, len(labels), batch_size):
        batch = labels[i:i + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        for d in sorted(resp.data, key=lambda x: x.index):    # 입력 순서 보장
            vecs.append(d.embedding)
    V = np.asarray(vecs, dtype=float)
    V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)   # 코사인 = 정규화 후 내적
    return V


# ==========================================================================
# 2) 코사인 거리 계층군집 (군집 수 미지정, 임계값으로 컷)
# ==========================================================================
def cluster_by_cosine(labels, V, distance_threshold):
    """코사인 거리(=1-유사도) average-linkage 계층군집 → distance_threshold 로 컷.
       distance_threshold ↓ = 더 촘촘(군집 많음), ↑ = 더 느슨(군집 적음).
       반환: list of clusters (list[list[str]])."""
    n = len(labels)
    if n <= 1:
        return [[l] for l in labels]
    d = pdist(V, metric='cosine')                        # condensed 코사인 거리
    Z = linkage(d, method='average')
    cids = fcluster(Z, t=distance_threshold, criterion='distance')
    groups = {}
    for lbl, c in zip(labels, cids):
        groups.setdefault(c, []).append(lbl)
    clusters = [sorted(v) for v in groups.values()]
    clusters.sort(key=lambda c: (-len(c), c[0]))         # 큰 군집부터 (결정적)
    return clusters


# ==========================================================================
# Run: activity 의미 임베딩 → 코사인 계층군집
# ==========================================================================
def run_step1(llm, df, embed_model="text-embedding-3-small",
              distance_threshold=0.2, act_col='activity'):
    """이벤트 로그의 unique activity 를 OpenAI 임베딩 후 코사인 계층군집으로 클러스터링.
       llm : llm_call 이 돌려준 OpenAI 클라이언트 (임베딩에 그대로 재사용)
       반환: list of clusters (list[list[str]]) — 의미가 비슷한 activity 무리."""
    print(">>> Running Step 1 (semantic activity clustering via OpenAI embeddings)")
    labels = sorted({str(a) for a in df[act_col].dropna().tolist() if str(a).strip()})
    print(f"    - unique activities: {len(labels)}")
    if not labels:
        return []
    V = embed_labels(labels, llm, model=embed_model)
    clusters = cluster_by_cosine(labels, V, distance_threshold=distance_threshold)
    print(f"    - clusters: {len(clusters)}")
    return clusters
