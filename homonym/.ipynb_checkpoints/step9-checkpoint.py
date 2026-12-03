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
# Prompts  (originals 로 구체성 기준 캘리브레이션 → 그 기준으로 H 가 homonym 인지 판정 → 아니면 삭제)
# ==========================================================================
# ===== 백업(구버전 프롬프트): 신버전 실패 시, 이름의 _ 제거 + 아래 신버전 삭제로 롤백 =====
SYSTEM_PROMPT_STEP8 = """### Role
You are a Process Mining Data Analyst. A HOMONYM is a single activity label that secretly merges several distinct real-world activities under one name. How specific an activity label is EXPECTED to be varies from one event log to another - so you must NOT judge H's label specificity in the absolute. Instead, use the candidate ORIGINAL activities - their labels TOGETHER WITH the process roles/contexts they occupy - to calibrate the level of specificity a normal activity label carries IN THIS LOG. Then, against that calibrated baseline, look at H's process role/context (read together with its label) and decide whether H really behaves like a homonym. If, by this log's own standard, H does NOT look like a homonym, output false to remove it.

### Key Concepts
- Original activity: a normal, properly-specific activity for this log. The originals - their NAMES and their PROCESS ROLES/CONTEXTS together - define the SPECIFICITY BASELINE: how granular a single activity is in this log, and how tightly a label corresponds to one process role.
- Homonym H: a label that merges several distinct activities, so - relative to this log's normal granularity - its process role is OVER-BROAD: it spans several of the roles the originals occupy and cannot be reduced to one specific activity.
- Label specificity is RELATIVE: a label that looks generic in one log may be perfectly specific in another. Judge specificity only against the baseline set by the originals, NEVER from the label in the absolute.
- Two sources of meaning: LEXICAL (what the name implies) and BEHAVIORAL (what the process variants reveal - predecessors/successors, workflow stage). Use both, but anchor "how specific should this be" to the originals' baseline.

### Input
- the candidate homonym H,
- H's OWN representative process variants (windows centered on H),
- for EACH candidate original, its OWN representative process variants (windows centered on that original).
Each variant is an ordered window: up to {W} activities before -> the CENTER (an occurrence of H or an original) -> up to {W} after; a single `<START>` or `<END>` marks a case boundary.

### How to Decide
1. Calibrate the baseline: from the candidate originals' NAMES and their process variants (their roles/contexts), infer the level of specificity a normal activity has in this log - how granular one activity is, and how tightly a label corresponds to a single process role.
2. Read H's process role/context from H's own variants (its predecessors/successors, its position in the flow), together with H's label.
3. Judge H against the baseline: does H behave like a homonym - i.e., at this log's granularity its process role is OVER-BROAD, spanning several of the originals' distinct roles, so it cannot be pinned to one specific activity? Or does it behave like just another normal, specific activity by this log's standard?
4. Keep (true) if H shows the homonym pattern relative to the baseline (an over-broad role spanning several of the originals' roles, not reducible to one).
5. Remove (false) if, by this log's own standard, H does NOT look like a homonym - its process role is as specific and single as a normal activity.
6. Anchor the specificity judgment to the originals' baseline, not to H's label alone. When it is genuinely unclear, keep (true).

### Constraints
- Judge ONLY this single candidate homonym H.
- Base the decision on the provided variants and the activity names; do not invent context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{"response": true}    -> by this log's standard H behaves like a homonym (keep it)
{"response": false}   -> by this log's standard H is a normal specific activity, not a homonym (remove it)
"""

USER_PROMPT_STEP8 = """### Task
Judge whether the candidate homonym "{HOMONYM}" really behaves like a homonym. Do NOT judge its label's specificity in the absolute - first use the candidate originals (their NAMES and their PROCESS ROLES/CONTEXTS) to calibrate how specific a normal activity is in this log, then, against that baseline, look at H's process role/context (read with its label). If, by this log's own standard, H does NOT look like a homonym (its role is as specific/single as a normal activity), answer false (remove); otherwise answer true (keep).

### Input Data
- Candidate homonym H: "{HOMONYM}"
- Candidate originals: {ORIGINALS}

H's OWN process variants (centered on "{HOMONYM}"; each = up to {W} activities before -> "{HOMONYM}" -> up to {W} after; a single `<START>`/`<END>` marks a case boundary):
{HOMONYM_VARIANTS}

Each candidate original's OWN process variants (centered on that original):
{ORIGINAL_BLOCKS}

### Steps
1. From the candidate originals' names + their variants, infer this log's baseline: how specific a normal activity is, and how a label maps to a single process role.
2. Read H's process role/context from its variants (together with its label).
3. Against that baseline, decide whether H's role is over-broad / spans several originals' roles (homonym) or as specific/single as a normal activity. If it does NOT look like a homonym by this log's standard, answer false; otherwise answer true. When unclear, keep (true).

### Output
Return ONLY the JSON object: {"response": true} to keep, or {"response": false} to remove.
"""


# ==========================================================================
# 문맥 / 윈도우 / 클러스터링  (case 그룹별 window 추출용, self-contained)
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


def homonym_variants(H, originals, case_seq, occ, act_cases, W, k_min, k_max):
    """H 관련 대표 variant.
       = [H만 있고 어떤 original 도 없는 케이스의 H중심 클러스터 대표]
       + [H 와 원본 중 하나 이상(OR) 이 공존하는 케이스의 H중심 클러스터 대표]  (각각 클러스터링 후 합침)"""
    cases_H = act_cases.get(H, set())
    cases_any_O = set()
    for o in originals:
        cases_any_O |= act_cases.get(o, set())
    H_only = cases_H - cases_any_O
    H_both = cases_H & cases_any_O
    return _dedup(cluster_reps(_win(H, H_only, case_seq, occ, W), k_min, k_max)
                + cluster_reps(_win(H, H_both, case_seq, occ, W), k_min, k_max))


def original_variants(H, O, case_seq, occ, act_cases, W, k_min, k_max):
    """원본 O 관련 대표 variant.
       = [O만 있고 H 는 없는 케이스의 O중심 클러스터 대표]
       + [H 와 O 가 공존하는 케이스의 O중심 클러스터 대표]  (각각 클러스터링 후 합침)"""
    cases_H = act_cases.get(H, set())
    cases_O = act_cases.get(O, set())
    O_only = cases_O - cases_H
    O_both = cases_O & cases_H
    return _dedup(cluster_reps(_win(O, O_only, case_seq, occ, W), k_min, k_max)
                + cluster_reps(_win(O, O_both, case_seq, occ, W), k_min, k_max))


def _fmt(reps, indent=""):
    return "\n".join(f"{indent}- {r}" for r in reps) if reps else f"{indent}  (none)"


# ==========================================================================
# Run: homonym 마다 H-관련 / 원본별 variant 로 SUBSTITUTION TEST → 진짜 homonym 만 유지
# ==========================================================================
def run_step8(llm, model_, llm_repetition, current_df, res_s7, org_list,
              W=10, k_min=5, k_max=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    print(f">>> Running Step 8 (homonym validation via vagueness/specificity test, x{llm_repetition})")
    wlen = 2 * W + 1
    system_content = SYSTEM_PROMPT_STEP8.replace("{WLEN}", str(wlen)).replace("{W}", str(W))
    case_seq, occ, act_cases = build_context(current_df, org_list,
                                             case_col=case_col, time_col=time_col, act_col=act_col)
    step8_output = {}
    for H, originals in tqdm(res_s7.items(), desc="Step 8"):
        originals = list(originals)
        h_reps = homonym_variants(H, originals, case_seq, occ, act_cases, W, k_min, k_max)
        # 원본별 variant 블록
        blocks = []
        for o in originals:
            o_reps = original_variants(H, o, case_seq, occ, act_cases, W, k_min, k_max)
            blocks.append(f'Candidate original "{o}" (variants centered on "{o}"):\n{_fmt(o_reps, indent="  ")}')
        user_prompt = (USER_PROMPT_STEP8
                       .replace("{WLEN}", str(wlen)).replace("{W}", str(W))
                       .replace("{HOMONYM}", str(H))
                       .replace("{ORIGINALS}", json.dumps(originals, ensure_ascii=False))
                       .replace("{HOMONYM_VARIANTS}", _fmt(h_reps))
                       .replace("{ORIGINAL_BLOCKS}", "\n\n".join(blocks)))
        prompt = [{"role": "system", "content": system_content},
                  {"role": "user", "content": user_prompt}]

        yes = 0
        for _ in range(llm_repetition):
            result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            if result['response']:                         # True = 진짜 homonym (keep)
                yes += 1
        if yes * 2 > llm_repetition:                       # strict 과반 true 만 keep (동점 포함 미달 → 삭제)
            step8_output[H] = originals
    print(f"    - remaining homonyms: {len(step8_output)}")
    return step8_output
