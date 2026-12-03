import json
import numpy as np
from collections import Counter, defaultdict
from tqdm import tqdm
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from util import llm_gen
import warnings
warnings.filterwarnings('ignore')


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_SYNONYM_STEP5 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE pair of activity labels from an event log, together with representative PROCESS VARIANTS of each label — windows of the surrounding flow taken from real cases. Decide whether the two labels are SYNONYMOUS — two different names recording the SAME activity — or two different activities.

### Key Concepts
- **Synonymous Labels**: two DIFFERENT label strings recording the SAME activity. Being interchangeable names for one step, they occupy the SAME position in the process: a case passes through that position under one name or the other, surrounded by the same kind of steps.
- **Process variant**: a window around ONE occurrence of the label — up to {W} activities before -> the CENTER (the label itself) -> up to {W} after; a single `<START>` or `<END>` marks a case boundary. Several representative windows are shown per label, so together they describe where that label typically sits.
- **How to read a position from the variants**: infer it from (i) which activities typically PRECEDE and FOLLOW the center, (ii) where the center sits relative to `<START>`/`<END>` (early / middle / late in the case), and (iii) which stage of the overall workflow those surroundings belong to.
- **Neighbour names are unreliable as strings**: the surrounding activities carry the same imperfection, so ONE real step may appear under SEVERAL different neighbour names. Do not require identical neighbour strings — interpret what each neighbour DENOTES and compare the positions at that level.
- **Two labels recording the same activity rarely share a case**: since one is used instead of the other, they usually appear in DIFFERENT cases. Finding the other label sitting right next to the center, as a normal step of the same flow, is evidence that the two are different activities.
- **NOT synonymous — different activities that merely look or sound similar:**
  - Labels differing in a content word that names a different object, target, tier, or method.
  - The same activity plus a real qualifier that changes its scope or urgency.
  - One label being another plus instance-specific noise (IDs, codes, timestamps, resource names).

### Input
- The activity pair to judge.
- Representative process variants centered on each label of the pair.

### How to Decide
1. From the variants of label A, infer the position(s) A occupies in the process — what precedes and follows it, and where it sits in the case.
2. From the variants of label B, infer its position(s) the same way.
3. Compare the two positions, matching the neighbours by what they denote rather than by their strings, and weigh that against what the two names mean.
4. Answer true when the evidence supports that the two labels record one and the same activity.
5. Answer false when they clearly do not: their positions belong to different stages of the workflow with no plausible overlap, or their names denote different objects / targets / methods.
6. When the evidence is genuinely borderline, answer true.

### Constraints
- Judge ONLY this single pair, from the provided variants and the two activity names; do not invent context.
- Answer with a single boolean.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{ "response": true }    -> the two labels are synonymous
{ "response": false }   -> they are different activities
"""

USER_PROMPT_SYNONYM_STEP5 = """
### Task
Decide whether the two activity labels below are synonymous — two names for the SAME activity — by comparing the positions they occupy in the process, read from their representative process variants.

### Input Data
- Activity pair to judge:
  A: "{ACT_A}"
  B: "{ACT_B}"

Process variants centered on A "{ACT_A}" (each = up to {W} activities before -> "{ACT_A}" -> up to {W} after; a single `<START>`/`<END>` marks a case boundary):
{VARIANTS_A}

Process variants centered on B "{ACT_B}":
{VARIANTS_B}

### Steps
1. From A's variants, infer where A sits in the process — its predecessors, successors and position in the case.
2. From B's variants, infer where B sits the same way.
3. Compare the two positions, matching neighbours by what they denote rather than by their strings, together with what the two names mean.
4. Answer true if they record one and the same activity; answer false only if they clearly belong to different activities. When borderline, answer true.

### Output
Return ONLY the JSON object: { "response": true } or { "response": false }.
"""


# ==========================================================================
# 문맥 / 윈도우 / 대표 variant  (homonym step7/8 방식)
# ==========================================================================
def build_context(current_df, case_col='case_id', time_col='timestamp', act_col='activity'):
    """case_seq(케이스별 활동 시퀀스), occ(activity -> [(cid, idx), ...]) 준비."""
    base = current_df.sort_values([case_col, time_col])
    case_seq = base.groupby(case_col)[act_col].agg(list)
    occ = defaultdict(list)
    for cid, seq in case_seq.items():
        for i, a in enumerate(seq):
            occ[str(a)].append((cid, i))
    return case_seq, occ


def _win(activity, case_seq, occ, W, start_tok='<START>', end_tok='<END>'):
    """activity 등장마다 앞뒤 최대 W개 window (경계에 닿으면 START/END 를 한 번만)."""
    c = Counter()
    for cid, i in occ.get(str(activity), []):
        seq = case_seq[cid]; L = len(seq)
        left = list(seq[max(0, i - W):i])
        if i - W < 0:
            left = [start_tok] + left
        right = list(seq[i + 1:i + W + 1])
        if i + W >= L:
            right = right + [end_tok]
        c[tuple(left + [seq[i]] + right)] += 1
    return c


def _to_matrix(counter):
    docs, wins = [], []
    for win, f in counter.items():
        d = dict(Counter(win))
        for _ in range(f):                                  # 빈도만큼 복제 → 잦은 window 에 가중
            docs.append(d); wins.append(win)
    X = DictVectorizer(sparse=True).fit_transform(docs)
    return X, wins


def cluster_reps(counter, k_max=10, k_min=2, random_state=42):
    """window Counter → KMeans(silhouette 최적 k) → 각 클러스터 대표(centroid 최근접) window.
       클러스터링이 불가하면 빈출 window 상위 k_max 개로 대체. 최대 k_max 개 반환."""
    if not counter:
        return []
    X, wins = _to_matrix(counter)
    n = X.shape[0]
    hi = min(k_max, n - 1)
    if X.shape[1] < 2 or hi < k_min:
        return [' -> '.join(map(str, w)) for w, _ in counter.most_common(k_max)]
    best = None
    for k in range(k_min, hi + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        if len(set(labels)) < 2:
            continue
        s = silhouette_score(X, labels, sample_size=min(500, n), random_state=random_state)
        if best is None or s > best['sil']:
            best = {'sil': s, 'labels': labels, 'km': km, 'k': k}
    if best is None:
        return [' -> '.join(map(str, w)) for w, _ in counter.most_common(k_max)]
    dist = best['km'].transform(X)
    reps = []
    for c in range(best['k']):
        mem = np.where(best['labels'] == c)[0]
        if len(mem) == 0:
            continue
        closest = mem[np.argmin(dist[mem, c])]              # centroid 최근접 = 대표
        reps.append((int(len(mem)), ' -> '.join(map(str, wins[closest]))))
    reps.sort(key=lambda x: -x[0])                          # 큰 클러스터부터
    return [w for _, w in reps][:k_max]


def _fmt(reps):
    return "\n".join(f"- {r}" for r in reps) if reps else "  (none)"


# ==========================================================================
# Run: 쌍마다 대표 process variant 로 LLM 판정 → False 인 쌍 삭제
# ==========================================================================
def run_step5(llm, model_, current_df, res_s4, W=5, k_max=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    """res_s4 (쌍 이중 리스트)의 각 쌍에 대해, 두 activity 각각의 대표 process variant
       (앞뒤 W개 window, 최대 k_max 개)를 LLM 에 제시해 synonym 여부를 판정.
       False 인 쌍은 삭제.  반환: list[list[str]] — 살아남은 쌍"""
    print(">>> Running Step 5 (LLM pair judgment via process variants)")
    case_seq, occ = build_context(current_df, case_col, time_col, act_col)
    system_content = SYSTEM_PROMPT_SYNONYM_STEP5.replace("{W}", str(W))

    reps_cache = {}
    def reps_of(a):
        if a not in reps_cache:
            reps_cache[a] = cluster_reps(_win(a, case_seq, occ, W), k_max=k_max)
        return reps_cache[a]

    kept = []
    for a, b in tqdm(res_s4, desc="Step 5"):
        user_prompt = (USER_PROMPT_SYNONYM_STEP5
                       .replace("{W}", str(W))
                       .replace("{ACT_A}", str(a))
                       .replace("{ACT_B}", str(b))
                       .replace("{VARIANTS_A}", _fmt(reps_of(str(a))))
                       .replace("{VARIANTS_B}", _fmt(reps_of(str(b)))))
        prompt = [{"role": "system", "content": system_content},
                  {"role": "user", "content": user_prompt}]
        res = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        if res.get('response') is True:                      # True 인 쌍만 유지
            kept.append([a, b])
    print(f"    - pairs: {len(res_s4):,} -> {len(kept):,}")
    return kept
