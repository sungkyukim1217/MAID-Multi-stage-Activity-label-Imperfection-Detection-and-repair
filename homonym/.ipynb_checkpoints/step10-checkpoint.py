import json, warnings
import numpy as np
from tqdm import tqdm
from util import llm_gen
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
warnings.filterwarnings('ignore')


# ==========================================================================
# Prompt  (치환 시뮬레이션 검증: homonym 을 originals 로 바꿨을 때
#          process variant 가 더 구체적·타당해지면 진짜 homonym → keep, 아니면 remove)
# ==========================================================================
SYSTEM_PROMPT_STEP10 = """### Role
You are a Process Mining Data Analyst. A HOMONYM is a single activity label that secretly stands for SEVERAL distinct real-world activities (its "original activities") merged under one broad name. You are given one candidate homonym, its candidate original activities, and process variants (cases that contain the homonym), grouped by how many times the homonym occurs in the case. Decide whether the homonym is GENUINE: imagine replacing each occurrence of the homonym in these variants with whichever original activity best fits that position, and judge whether the resulting variants become MORE SPECIFIC while staying logically COHERENT (making better process sense). If such a substitution consistently yields more specific, sensible processes, output true; otherwise output false.

### Key Concepts
- Homonym: one broad label that merges several distinct activities under a single name.
- Original activities: the specific activities the homonym is believed to stand for.
- Substitution simulation: mentally replacing each occurrence of the homonym in a variant with the ONE original activity that best fits its surrounding context (its predecessors/successors and position). The original activities may ALSO appear explicitly elsewhere in the same variant (the merge was only partial); that is normal and is not a reason to reject.
- GENUINE homonym (true): after substitution, each vague homonym occurrence becomes a concrete, more specific activity AND the variant still flows logically - the originals fit naturally into the positions the homonym occupied. Different occurrences may map to different originals, which is exactly what a merged label looks like.
- FALSE homonym (false): the originals do NOT fit the positions the homonym occupies; substitution makes the flow incoherent; or the originals are unrelated to how the homonym is actually used. In these cases the label should NOT be treated as a homonym.

### Input
- The full list of the log's activity labels (all activities in the log). Use it to understand the overall process/domain the log records and to interpret the terse labels correctly.
- The candidate homonym activity name.
- Its candidate original activities (a list).
- Process variants that contain the homonym, grouped by the number of times the homonym occurs in the case. Each variant is an ordered sequence of activities.

### How to Decide
1. First, from the full activity list, understand the overall process and domain the log records (what workflow it is and what the activities mean). Then read the variants to see WHERE and in WHAT context the homonym occurs - its predecessors/successors, its position, and how its role varies across occurrences and across the different occurrence-count groups.
2. For each occurrence of the homonym, judge which of the given original activities most plausibly belongs in that position. An original already appearing next to the homonym is expected (partial merge).
3. Simulate the substitution across the variants and check TWO things together: (a) SPECIFICITY - does each homonym occurrence turn into a concrete, more specific activity? and (b) COHERENCE - does the resulting variant still make sense as a process, with the substituted originals fitting their positions and the overall flow?
4. Output true if the substitution consistently improves specificity while staying coherent (a genuine homonym worth splitting into its originals). Output false only if the originals do not fit or the substitution breaks the process logic.
5. When the evidence is genuinely mixed or borderline, lean toward true (keep).

### Constraints
- Judge ONLY this one candidate homonym and its given originals.
- Base your decision solely on the provided variants and activity names; do not invent context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{"response": true}    -> genuine homonym: substituting the originals makes the processes more specific and coherent (keep it)
{"response": false}   -> not a genuine homonym: the substitution does not make sense (remove it)
"""

USER_PROMPT_STEP10 = """### Task
Decide whether "{HOMONYM}" is a genuine homonym of the given original activities. Imagine replacing each occurrence of "{HOMONYM}" in the variants below with whichever original activity best fits that position, and judge whether the variants become MORE SPECIFIC while staying logically COHERENT. Answer true to keep, false to remove.

### Input Data
- All activity labels in the log (for understanding the overall process/domain):
{ACTIVITY_LIST}
- Homonym activity: "{HOMONYM}"
- Candidate original activities: {ORIGINALS}
- Process variants containing the homonym, grouped by how many times "{HOMONYM}" occurs in the case (each line is one ordered variant):
{VARIANTS}

### Steps
1. Use the full activity list to understand the overall process the log records, then from the variants infer where and in what context "{HOMONYM}" occurs (its predecessors/successors and position) and how its role varies.
2. For each occurrence, decide which original activity best fits that position (originals co-occurring in the variant is expected).
3. Simulate the substitution and check (a) specificity gain and (b) process coherence TOGETHER.
4. Answer true if the substitution consistently yields more specific, coherent processes; false if the originals do not fit or the substitution breaks the process logic. When borderline, keep (true).

### Output
Return ONLY the JSON object: {"response": true} to keep, or {"response": false} to remove.
"""


# ==========================================================================
# 클러스터링 / medoid  (occ_set_clusters 와 동일한 set 표현·silhouette 선택)
# ==========================================================================
def _cluster_medoids(grp, docs, k_max=5, n_init=30, rs=42):
    """set(활동 존재) 벡터 docs 를 KMeans+silhouette 로 최적 k 군집화한 뒤,
       각 군집의 중심 최근접(medoid) 케이스 id 를 큰 군집 순으로 반환.
       (occ_set_clusters 의 _best_cluster 와 동일한 표현·k 선택 규칙)"""
    m = len(docs)
    X = DictVectorizer(sparse=True).fit_transform(docs)
    if m < 3:                                              # 너무 작으면 1 군집: 평균 최근접 1개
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
    if best is None:                                       # 못 나눔 → 1 군집(평균 최근접)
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
        medoid = mem[np.argmin(dist[mem, c])]              # 군집 중심 최근접 = 대표 케이스
        reps.append((int(len(mem)), grp[int(medoid)]))
    reps.sort(key=lambda x: -x[0])                          # 큰 군집부터
    return [cid for _, cid in reps]


def _medoid_variants(H, case_seq, case_set, coverage=0.95, max_occ=10, k_max=5, n_init=30,
                     min_occ_levels=2, rs=42):
    """homonym H 의 '등장 횟수(회)' 버킷마다 클러스터 medoid 케이스를 뽑는다.
       등장 횟수 오름차순으로 진행하되, 앞쪽 min_occ_levels 개 버킷(예: 1회·2회)은 무조건 포함하고
       그 뒤부터 다음 중 먼저 걸리는 쪽에서 중단: (1) 누적 케이스 ≥ 전체의 coverage, (2) 등장 횟수 > max_occ.
       (occ≥2 버킷엔 한 케이스에 여러 뜻이 공존하는 병합 증거가 있어, coverage 컷에 잘리지 않게 보장.)
       반환: [(occ_count, [medoid case_id, ...]), ...]  (occ 오름차순)."""
    occ = {cid: seq.count(H) for cid, seq in case_seq.items() if H in seq}   # H 포함 케이스별 등장 횟수
    if not occ:
        return []
    total = len(occ)
    cum = 0
    out = []
    for idx, k in enumerate(sorted(set(occ.values()))):
        if k > max_occ:                                    # 최대 등장 초과 → 이후 버킷 스킵
            break
        grp = [cid for cid, c in occ.items() if c == k]
        docs = [{a: 1 for a in case_set[cid] if a != H} for cid in grp]      # 활동 집합(H 제외) one-hot
        out.append((k, _cluster_medoids(grp, docs, k_max=k_max, n_init=n_init, rs=rs)))
        cum += len(grp)
        # 앞 min_occ_levels 개 버킷은 무조건 포함, 그 뒤부터 coverage 조기중단 적용
        if idx + 1 >= min_occ_levels and cum >= coverage * total:
            break
    return out


def _fmt_variants(buckets, case_seq):
    """버킷(등장 횟수) 별로 medoid 케이스의 process variant(활동 순서)만 나열."""
    blocks = []
    for k, cids in buckets:
        lines = [f"[homonym occurs {k}x]"]
        for cid in cids:
            lines.append(f"- {' -> '.join(map(str, case_seq[cid]))}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# ==========================================================================
# Run: homonym 마다 medoid process variant 로 치환 시뮬레이션 검증 → False 면 제거
# ==========================================================================
def run_step10(llm, model_, current_df, res_s9, org_list,
               coverage=0.95, max_occ=10, k_max=5, n_init=30, min_occ_levels=2,
               act_col='activity', case_col='case_id', time_col='timestamp', rs=42):
    """org 활동만 남긴 로그에서, 각 homonym 을 포함한 케이스를 등장 횟수별로 나눠 클러스터링하고,
       각 (횟수)버킷 클러스터의 medoid 케이스 process variant 를 LLM 에 제시.
       LLM 은 'homonym 을 originals 로 치환 시뮬레이션했을 때 process variant 가 더 구체적·타당해지나'를
       판단 → True 면 유지, False 면 제거.  반환: res_s10 = {homonym: [originals...]}."""
    print(">>> Running Step 10 (substitution-simulation validation via medoid process variants)")
    d = current_df[current_df[act_col].isin(org_list)]                          # org 활동만 남김
    d = d.sort_values([case_col, time_col])
    case_seq = {cid: list(s) for cid, s in d.groupby(case_col)[act_col].agg(list).items()}  # 시간순 활동열(org)
    case_set = {cid: set(s) for cid, s in case_seq.items()}                     # 클러스터용 활동 집합
    act_list_json = json.dumps(sorted({str(a) for a in org_list}), ensure_ascii=False)  # 로그 전체 activity 리스트

    res_s10 = {}
    for H, originals in tqdm(res_s9.items(), desc="Step 10"):
        buckets = _medoid_variants(H, case_seq, case_set, coverage=coverage, max_occ=max_occ,
                                   k_max=k_max, n_init=n_init, min_occ_levels=min_occ_levels, rs=rs)
        if not buckets:                                    # variant 없음 → 보수적으로 유지
            res_s10[H] = list(originals)
            continue
        variants = _fmt_variants(buckets, case_seq)
        user_prompt = (USER_PROMPT_STEP10
                       .replace("{ACTIVITY_LIST}", act_list_json)
                       .replace("{HOMONYM}", str(H))
                       .replace("{ORIGINALS}", json.dumps(list(originals), ensure_ascii=False))
                       .replace("{VARIANTS}", variants))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_STEP10},
                  {"role": "user", "content": user_prompt}]
        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        if result.get('response'):                         # True = 진짜 homonym (keep)
            res_s10[H] = list(originals)
    print(f"    - remaining homonyms: {len(res_s10)}")
    return res_s10
