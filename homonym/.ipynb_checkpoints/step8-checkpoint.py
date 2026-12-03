import json, warnings
import numpy as np
from collections import Counter, defaultdict
from tqdm import tqdm
from util import llm_gen
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
warnings.filterwarnings('ignore')


# ==========================================================================
# Prompts  (step7 input(H·O pairwise variant) + step9 calibration 판단)
#   (H, O) 쌍마다: O 가 homonym H 의 진짜 구성원(부분집합)인지 종합 판정 → 아니면 O 제거
# ==========================================================================
# ===== 백업(현재 마음에 드는 버전): 롤백 시 이름의 _ 제거 + 아래 활성 삭제 =====
SYSTEM_PROMPT_STEP8_ = """### Role
You are a Process Mining Data Analyst. A HOMONYM is a single activity label that secretly merges several distinct real-world activities (its "originals") under one broad umbrella name. You are given ONE homonym H and ONE candidate original O proposed as one of the activities H merges. Decide whether O GENUINELY BELONGS to H - i.e., whether O is one of the specific activities that the umbrella label H stands for (a genuine constituent / subset of H). Judge comprehensively from the process roles/contexts of H and O AND their labels TOGETHER - never from the labels alone (a label is only a name for a real step, always weighed with the process role). Give O the benefit of the doubt - remove it only when it CLEARLY does not belong; when in doubt, keep.

### Key Concepts
- Homonym H: a broad umbrella label merging several distinct activities; across its occurrences it covers SEVERAL roles/contexts.
- Candidate original O: a specific activity proposed to be one of H's merged constituents.
- Genuine constituent (subset): O is one of the specific activities the homonym stands for - O's process role/context is one that H ALSO covers (O fits within the set of roles H spans), and O's overall meaning (role + label together) is consistent with what H represents. O need NOT be a literal lexical specialization of H's name.
- You cannot judge a label's specificity in the absolute (it varies by log) - read O's and H's labels TOGETHER WITH their process roles/contexts. O should look like a specific sub-activity that the broader H could stand in for.
- Two sources of meaning: LEXICAL (the labels) and BEHAVIORAL (the process variants - surrounding flow / position). Use both TOGETHER - never decide from the labels alone; a compatible process role/context matters as much as the names.
- How to READ a process role/context from the variants: each variant is a window around ONE occurrence of the activity (the CENTER). Infer its role from (i) which activities typically PRECEDE and FOLLOW the center (its predecessors/successors), (ii) WHERE it sits relative to `<START>`/`<END>` (early / middle / late in the case), and (iii) which stage of the overall workflow those surroundings belong to. That inferred position-and-function IS the activity's role/context.

### Input
For one (homonym, candidate) pair you receive:
- the homonym activity name and the candidate original activity name,
- representative process variants centered on the HOMONYM (the roles/contexts H covers),
- representative process variants centered on the CANDIDATE (its role/context).
Each variant is an ordered window: up to {W} activities before -> the CENTER (an occurrence of the homonym or the candidate) -> up to {W} after; a single `<START>` or `<END>` marks a case boundary.

### How to Decide
1. From the HOMONYM variants, read each window's surrounding activities (what PRECEDES and FOLLOWS H) and its position relative to `<START>`/`<END>` to infer which workflow role(s)/context(s) H covers - it may span several, since it merges activities. Also note what H's label broadly names.
2. From the CANDIDATE variants, infer O's process role/context the SAME way - from the activities that precede/follow O and where it sits in the case - and note what O's label names.
3. Judge comprehensively - the process roles/contexts AND the labels TOGETHER, never the labels alone - whether O is a genuine constituent of H: does O's role/context fall within the roles H covers, and is O's overall meaning consistent with what H represents?
4. Keep O (true) if it genuinely belongs to H - a specific activity that the umbrella H stands for.
5. Remove O (false) only if it CLEARLY does not belong when role and label are weighed together: its process role/context is clearly not one that H covers AND its meaning has no plausible connection to H (plainly unrelated, or O is itself clearly as broad/umbrella as H). If O shares a genuine role/context with H (a partial one is fine), keep it - but a merely superficial or coincidental overlap is not enough on its own. A label/name difference by itself - with a compatible role - is not a reason to remove.
6. When the evidence is genuinely borderline or unclear, KEEP - give O the benefit of the doubt.

### Constraints
- Judge ONLY this single (homonym, candidate) pair.
- Base the decision on the provided variants and the two activity names; do not invent context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{"response": true}    -> O genuinely belongs to H (keep it)
{"response": false}   -> O does not belong to H (remove it)
"""

USER_PROMPT_STEP8_ = """### Task
Decide whether the candidate original "{CANDIDATE}" genuinely belongs to the homonym "{HOMONYM}" - i.e., whether it is a specific activity that the umbrella label "{HOMONYM}" stands for (a genuine subset/constituent of it). Judge comprehensively from the process roles/contexts AND the labels TOGETHER - never from the labels alone. Give it the benefit of the doubt - remove it only when it clearly does not belong (a different part of the process, no plausible connection). If it shares even a partial role/context, keep it. A label/name difference by itself, with a compatible role, is not a reason to remove.

### Input Data
- Homonym: "{HOMONYM}"
- Candidate original: "{CANDIDATE}"

Process variants centered on the HOMONYM "{HOMONYM}" (the roles/contexts H covers; each = up to {W} activities before -> "{HOMONYM}" -> up to {W} after; a single `<START>`/`<END>` marks a case boundary):
{HOMONYM_VARIANTS}

Process variants centered on the CANDIDATE "{CANDIDATE}" (its role/context):
{CANDIDATE_VARIANTS}

### Steps
1. From the HOMONYM variants, infer the roles/contexts H covers - from the activities that precede/follow H and its position in the case - and what H broadly names.
2. From the CANDIDATE variants, infer O's role/context the same way (its predecessors/successors and position) and what it names.
3. Judge - roles/contexts AND labels TOGETHER, never labels alone - whether O is a genuine constituent of H.
4. Answer true if O plausibly belongs (keep); answer false ONLY if it clearly does not - plainly unrelated, or clearly as broad/umbrella as H. A genuine (even partial) role overlap, or a label difference with a compatible role, is not grounds to remove; a merely superficial overlap is not enough to keep on its own. When genuinely unclear or borderline, keep.

### Output
Return ONLY the JSON object: {"response": true} to keep, or {"response": false} to remove.
"""




# ==========================================================================
# 문맥 / 윈도우 / 클러스터링  (case 그룹별 window 추출용, self-contained; step7 과 동일)
# ==========================================================================
def build_context(current_df, org_list, case_col='case_id', time_col='timestamp', act_col='activity'):
    """org 필터 후 case_seq(케이스별 순서), occ(activity->등장위치), act_cases(activity->등장 케이스) 반환."""
    base = current_df[current_df[act_col].isin(org_list)].sort_values([case_col, time_col])
    case_seq = base.groupby(case_col)[act_col].agg(list)
    occ = defaultdict(list)
    act_cases = defaultdict(set)
    for cid, seq in case_seq.items():
        for i, a in enumerate(seq):
            occ[a].append((cid, i))
        for a in set(seq):
            act_cases[a].add(cid)
    return case_seq, occ, act_cases


def _win(activity, allowed, case_seq, occ, W, start_tok='<START>', end_tok='<END>'):
    """allowed 케이스들 안의 activity 등장마다 앞뒤 최대 W개 window (경계에 닿으면 START/END 를 한 번만)."""
    c = Counter()
    for cid, i in occ.get(activity, []):
        if cid not in allowed:
            continue
        seq = case_seq[cid]; L = len(seq)
        left  = list(seq[max(0, i - W):i])
        if i - W < 0:                                  # 케이스 시작에 닿으면 <START> 한 번만
            left = [start_tok] + left
        right = list(seq[i + 1:i + W + 1])
        if i + W >= L:                                 # 케이스 끝에 닿으면 <END> 한 번만
            right = right + [end_tok]
        c[tuple(left + [seq[i]] + right)] += 1
    return c


def _to_matrix(counter):
    docs, wins = [], []
    for win, f in counter.items():
        d = dict(Counter(win))
        for _ in range(f):
            docs.append(d); wins.append(win)
    X = DictVectorizer(sparse=True).fit_transform(docs)     # raw 카운트 (TF-IDF 없음)
    return X, wins


def cluster_reps(counter, k_min, k_max, random_state=42):
    """window Counter → KMeans(silhouette 최적 k) → 각 클러스터 centroid 최근접 window(대표) 리스트.
       비어있으면 [], 클러스터 불가하면 빈출 window 로 대체."""
    if not counter:
        return []
    X, wins = _to_matrix(counter)
    n = X.shape[0]
    hi = min(k_max, n - 1)                                  # k ≤ occurrence 수
    if X.shape[1] < 2 or hi < k_min:
        return [' → '.join(w) for w, _ in counter.most_common(10)]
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
        return [' → '.join(w) for w, _ in counter.most_common(10)]
    dist = best['km'].transform(X)
    reps = []
    for c in range(best['k']):
        mem = np.where(best['labels'] == c)[0]
        if len(mem) == 0:                                  # 빈 클러스터 스킵 (argmin 에러 방지)
            continue
        closest = mem[np.argmin(dist[mem, c])]             # centroid 최근접 = 대표
        reps.append((int(len(mem)), ' → '.join(wins[closest])))
    reps.sort(key=lambda x: -x[0])                          # 큰 클러스터부터
    return [w for _, w in reps]


def _dedup(seq):
    """순서 유지하며 중복 window 문자열 제거."""
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def pair_variants(H, O, case_seq, occ, act_cases, W, k_min, k_max):
    """(homonym H, candidate O) 쌍의 H 관련 / O 관련 대표 variant.  (step7 과 동일)
       H 관련 = [H만 있는 케이스의 H중심 대표] + [H·O 공존 케이스의 H중심 대표]
       O 관련 = [O만 있는 케이스의 O중심 대표] + [H·O 공존 케이스의 O중심 대표]"""
    cases_H = act_cases.get(H, set())
    cases_O = act_cases.get(O, set())
    H_only = cases_H - cases_O
    both   = cases_H & cases_O
    O_only = cases_O - cases_H
    h_reps = _dedup(cluster_reps(_win(H, H_only, case_seq, occ, W), k_min, k_max)
                  + cluster_reps(_win(H, both,   case_seq, occ, W), k_min, k_max))
    o_reps = _dedup(cluster_reps(_win(O, O_only, case_seq, occ, W), k_min, k_max)
                  + cluster_reps(_win(O, both,   case_seq, occ, W), k_min, k_max))
    return h_reps, o_reps


def _fmt(reps):
    return "\n".join(f"- {r}" for r in reps) if reps else "  (none)"


# ==========================================================================
# Run: key 마다 각 value O 를 (H, O) pair 로 "O 가 H 의 구성원(부분집합)인가" 판정
#      → 아니면 그 O 제거, original 2개 미만이면 key 제외
# ==========================================================================
def run_step8(llm, model_, llm_repetition, current_df, res_s7, org_list,
              W=10, k_min=5, k_max=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    print(f">>> Running Step 8 (per-(H,O) subset judgment, x{llm_repetition})")
    wlen = 2 * W + 1
    system_content = SYSTEM_PROMPT_STEP8.replace("{WLEN}", str(wlen)).replace("{W}", str(W))
    case_seq, occ, act_cases = build_context(current_df, org_list,
                                             case_col=case_col, time_col=time_col, act_col=act_col)
    res_s8 = {}
    for H, originals in tqdm(res_s7.items(), desc="Step 8"):
        originals = list(originals)
        kept = []
        for idx, o in enumerate(originals):
            # 남은 후보를 다 합격시켜도 2개 못 채우면 이 key 는 어차피 삭제 → 스킵 (토큰 절약)
            if len(kept) + (len(originals) - idx) < 2:
                break
            h_reps, o_reps = pair_variants(H, o, case_seq, occ, act_cases, W, k_min, k_max)
            user_prompt = (USER_PROMPT_STEP8
                           .replace("{WLEN}", str(wlen)).replace("{W}", str(W))
                           .replace("{HOMONYM}", str(H))
                           .replace("{CANDIDATE}", str(o))
                           .replace("{HOMONYM_VARIANTS}", _fmt(h_reps))
                           .replace("{CANDIDATE_VARIANTS}", _fmt(o_reps)))
            prompt = [{"role": "system", "content": system_content},
                      {"role": "user", "content": user_prompt}]
            yes = 0
            for _ in range(llm_repetition):
                result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
                if result['response']:                     # True = 구성원 맞음(keep)
                    yes += 1
            if yes * 2 >= llm_repetition:                  # 과반 true(동점 포함) → keep
                kept.append(o)
        if len(kept) >= 2:                                 # original 2개 미만 key 제외
            res_s8[H] = kept
    print(f"    - remaining homonyms: {len(res_s8)}")
    return res_s8
