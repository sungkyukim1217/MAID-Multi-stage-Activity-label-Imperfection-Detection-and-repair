import json, warnings
import numpy as np
from tqdm import tqdm
from util import llm_gen
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
warnings.filterwarnings('ignore')


# ==========================================================================
# Prompt  (사이클 중재: 서로를 original 로 주장하는 homonym 무리 중 '진짜 umbrella' 1개 선택)
# ==========================================================================
SYSTEM_PROMPT_STEP11 = """### Role
You are a Process Mining Data Analyst. A HOMONYM is a single activity label that secretly merges SEVERAL distinct real-world activities under one broad name. You are given a GROUP of candidate homonyms that mutually list each other as their original activities - a contradiction, because they cannot each be an umbrella that contains the others. Using each candidate's process variants, decide which SINGLE candidate is the genuine over-broad homonym (the true umbrella); the others are really its constituents or narrower activities, not umbrellas in their own right. Return that one genuine homonym.

### Key Concepts
- Homonym (umbrella): a broad label whose role is OVER-BROAD - across its occurrences it spans several distinct positions/contexts because it merges several activities.
- The candidates in this group each claimed the others as their originals, so at most one can be the true umbrella. The genuine one behaves the most broadly / most vaguely relative to the others; the rest are more specific and could plausibly be parts that fit inside it.
- Process variant: an ordered activity sequence of a real case; a candidate's variants show WHERE and HOW BROADLY it occurs (its predecessors/successors and position).

### Input
- The full list of the log's activity labels (for understanding the overall process/domain).
- The group of mutually-entangled candidate homonyms; for EACH candidate: its name, its current original activities, and its representative process variants (grouped by how many times it occurs per case).

### How to Decide
1. From the full activity list, understand the overall process/domain the log records.
2. For each candidate, read its process variants to judge how broad/vague its role is - how many distinct positions/contexts it spans across the log.
3. The genuine homonym is the ONE whose role is the broadest / most over-loaded - the one the other candidates could plausibly be specific parts of.
4. Return that single candidate.

### Constraints
- Choose EXACTLY ONE name, copied exactly from the given group.
- Base the decision solely on the provided variants and activity names; do not invent context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{"response": "<the single genuine homonym>"}
"""

USER_PROMPT_STEP11 = """### Task
The candidate homonyms below mutually list each other as original activities (a contradiction). Using their process variants, pick the SINGLE genuine over-broad homonym (the true umbrella); the others are its constituents.

### Input Data
- All activity labels in the log (for understanding the overall process/domain):
{ACTIVITY_LIST}
- Mutually-entangled candidate homonyms (each: name, its current originals, and its process variants):
{GROUP_BLOCK}

### Steps
1. Use the full activity list to understand the overall process the log records.
2. For each candidate, judge from its process variants how broad / over-loaded its role is.
3. Pick the ONE whose role is broadest - the one the others could fit inside as specific parts.

### Output
Return ONLY the JSON object: {"response": "<one homonym name from the group>"}.
"""


# ==========================================================================
# 클러스터링 / medoid  (step10 과 동일한 set 표현·silhouette 선택)
# ==========================================================================
def _cluster_medoids(grp, docs, k_max=5, n_init=30, rs=42):
    """set(활동 존재) 벡터 docs 를 KMeans+silhouette 로 최적 k 군집화한 뒤,
       각 군집의 중심 최근접(medoid) 케이스 id 를 큰 군집 순으로 반환."""
    m = len(docs)
    X = DictVectorizer(sparse=True).fit_transform(docs)
    if m < 3:
        cen = np.asarray(X.mean(axis=0))
        d = np.sqrt(((X.toarray() - cen) ** 2).sum(1))
        return [grp[int(d.argmin())]]
    hi = min(k_max, m - 1)
    best = None
    for k in range(2, hi + 1):
        km = KMeans(n_clusters=k, n_init=n_init, random_state=rs).fit(X)
        if len(set(km.labels_)) < 2:
            continue
        s = silhouette_score(X, km.labels_)
        if best is None or s > best[0]:
            best = (s, km)
    if best is None:
        cen = np.asarray(X.mean(axis=0))
        d = np.sqrt(((X.toarray() - cen) ** 2).sum(1))
        return [grp[int(d.argmin())]]
    km = best[1]
    dist = km.transform(X)
    reps = []
    for c in range(km.n_clusters):
        mem = np.where(km.labels_ == c)[0]
        if len(mem) == 0:
            continue
        medoid = mem[np.argmin(dist[mem, c])]
        reps.append((int(len(mem)), grp[int(medoid)]))
    reps.sort(key=lambda x: -x[0])
    return [cid for _, cid in reps]


def _medoid_variants(H, case_seq, case_set, coverage=0.95, max_occ=10, k_max=5, n_init=30,
                     min_occ_levels=2, rs=42):
    """homonym H 의 등장 횟수 버킷마다 클러스터 medoid 케이스 (앞 min_occ_levels 버킷 무조건 포함)."""
    occ = {cid: seq.count(H) for cid, seq in case_seq.items() if H in seq}
    if not occ:
        return []
    total = len(occ)
    cum = 0
    out = []
    for idx, k in enumerate(sorted(set(occ.values()))):
        if k > max_occ:
            break
        grp = [cid for cid, c in occ.items() if c == k]
        docs = [{a: 1 for a in case_set[cid] if a != H} for cid in grp]
        out.append((k, _cluster_medoids(grp, docs, k_max=k_max, n_init=n_init, rs=rs)))
        cum += len(grp)
        if idx + 1 >= min_occ_levels and cum >= coverage * total:
            break
    return out


def _fmt_variants(buckets, case_seq):
    blocks = []
    for k, cids in buckets:
        lines = [f"[occurs {k}x]"]
        for cid in cids:
            lines.append(f"- {' -> '.join(map(str, case_seq[cid]))}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "  (none)"


# ==========================================================================
# 그래프 유틸 : key→key 포함관계 + SCC(서로 물고 물리는 무리) 추출
# ==========================================================================
def _dedup(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def _key_edges(res):
    """P -> Q 간선 = 'Q 가 P 의 value 에 있음(P 가 homonym Q 를 품음)', Q 도 key 인 것만."""
    keys = set(res)
    return {p: {q for q in res[p] if q in keys and q != p} for p in res}


def _sccs(nodes, edges):
    """서로 물고 물리는(상호 도달) 노드끼리 묶은 무리 리스트. (그래프 작아 O(n^2) 로 충분)"""
    reach = {}
    for v in nodes:
        seen, stack = set(), [v]
        while stack:
            x = stack.pop()
            for w in edges.get(x, ()):
                if w not in seen:
                    seen.add(w); stack.append(w)
        reach[v] = seen
    comps, assigned = [], set()
    for v in nodes:
        if v in assigned:
            continue
        comp = {v} | {w for w in nodes if w != v and w in reach[v] and v in reach.get(w, set())}
        assigned |= comp
        comps.append(comp)
    return comps


# ==========================================================================
# 사이클 중재 (LLM) : 무리 중 진짜 homonym 1개 선택
# ==========================================================================
def _arbitrate_cycle(llm, model_, members, res, case_seq, case_set, act_list_json, vparams):
    blocks = []
    for H in sorted(members):
        v = _fmt_variants(_medoid_variants(H, case_seq, case_set, **vparams), case_seq)
        blocks.append(f'### Candidate: "{H}"\n'
                      f'Its current original activities: {json.dumps(list(res[H]), ensure_ascii=False)}\n'
                      f'Process variants:\n{v}')
    user_prompt = (USER_PROMPT_STEP11
                   .replace("{ACTIVITY_LIST}", act_list_json)
                   .replace("{GROUP_BLOCK}", "\n\n".join(blocks)))
    prompt = [{"role": "system", "content": SYSTEM_PROMPT_STEP11},
              {"role": "user", "content": user_prompt}]
    result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
    w = result.get('response')
    if isinstance(w, list):
        w = w[0] if w else None
    if w not in members:                                  # 무효 응답 → 결정적 폴백(원본 많은 = 넓은 쪽)
        w = max(members, key=lambda m: (len(res.get(m, [])), m))
    return w


# ==========================================================================
# Run: key-in-value 얽힘 해소 → res_s11
#   Phase1 사이클(상호 포함) = LLM 중재로 승자 1개, 나머지는 승자에 흡수
#   Phase2 한 방향 포함 = 코드로 자식을 부모에 흡수(자식 originals 롤업, 자식 key 삭제)
#   Phase3 정리(중복 제거, value<2 key 삭제)
# ==========================================================================
def run_step11(llm, model_, current_df, res_s10, org_list,
               coverage=0.95, max_occ=10, k_max=5, n_init=30, min_occ_levels=2,
               act_col='activity', case_col='case_id', time_col='timestamp', rs=42):
    """res_s10 에서 'homonym key 가 다른 homonym 의 value 에 들어있는' 얽힘을 해소.
       - 서로 물고 물리는 무리(사이클)는 LLM 이 진짜 homonym 1개 선택, 나머지는 승자에 흡수.
       - 한 방향 포함은 코드로 자식을 부모에 흡수.
       반환: res_s11 = {homonym: [originals...]}."""
    print(">>> Running Step 11 (resolve homonym-in-homonym entanglements)")
    d = current_df[current_df[act_col].isin(org_list)].sort_values([case_col, time_col])
    case_seq = {cid: list(s) for cid, s in d.groupby(case_col)[act_col].agg(list).items()}
    case_set = {cid: set(s) for cid, s in case_seq.items()}
    act_list_json = json.dumps(sorted({str(a) for a in org_list}), ensure_ascii=False)
    vparams = dict(coverage=coverage, max_occ=max_occ, k_max=k_max,
                   n_init=n_init, min_occ_levels=min_occ_levels, rs=rs)

    res = {k: list(v) for k, v in res_s10.items()}        # 원본 보존
    n_cycles = n_merges = 0

    # ---- Phase 1: 사이클(상호 포함) 해소 ----
    while True:
        edges = _key_edges(res)
        cycle = next((c for c in _sccs(list(res), edges) if len(c) >= 2), None)
        if cycle is None:
            break
        winner = _arbitrate_cycle(llm, model_, cycle, res, case_seq, case_set, act_list_json, vparams)
        losers = cycle - {winner}
        for m in losers:                                  # loser 를 승자로 통합
            m_vals = res.pop(m, [])
            res[winner].extend(m_vals)                    # loser originals 를 승자로 롤업
            for p in res:                                 # 다른 리스트의 m → winner 로 치환
                if m in res[p]:
                    res[p] = [winner if x == m else x for x in res[p]]
        res[winner] = _dedup([x for x in res[winner] if x != winner])   # 자기참조·중복 제거
        n_cycles += 1

    # ---- Phase 2: 한 방향 포함 해소 (코드 병합) ----
    while True:
        keys = set(res)
        target = next((q for q in res if any(q in res[p] and p != q for p in res)), None)
        if target is None:                                # 더 이상 key 가 다른 key 의 value 에 없음
            break
        q_vals = res.pop(target)                          # 자식 target 제거
        for p in res:                                     # target 을 품던 모든 부모에 흡수
            if target in res[p]:
                res[p] = _dedup([x for x in res[p] if x != target] + list(q_vals))
        n_merges += 1

    # ---- Phase 3: 정리 ----
    res11 = {k: _dedup(v) for k, v in res.items()}
    res11 = {k: v for k, v in res11.items() if len(v) >= 2}   # value 2 미만 key 삭제
    print(f"    - cycles arbitrated: {n_cycles},  one-way merges: {n_merges},  remaining homonyms: {len(res11)}")
    return res11
