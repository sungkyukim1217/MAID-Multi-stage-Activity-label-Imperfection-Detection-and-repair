import json, warnings
import numpy as np
from collections import Counter, defaultdict
from tqdm import tqdm
from util import llm_gen
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_STEP7 = """### Role
You are a Process Mining Data Analyst. A HOMONYM is a single activity label that secretly merges several distinct real-world activities under one name. You are given ONE homonym activity and ONE candidate original activity that was proposed as one of the real activities merged into that homonym. Using the process contexts provided, you decide whether the candidate is genuinely one of the homonym's original activities, or was matched by mistake and should be removed.

### Key Concepts
- Homonym: one activity label that lumps together several distinct real activities.
- Candidate original: an activity proposed to be one of those merged real activities.
- Process variant (context): a short slice of a case showing the activities immediately around an occurrence of the homonym or the candidate.
- A GENUINE original occupies the same process position as the homonym - it appears in the same kind of surrounding flow, as if it were one of the activities the homonym stands in for. A WRONG match sits in a clearly different part of the process, with unrelated surrounding activities and no semantic connection.

### Input
For one (homonym, candidate) pair you receive:
- the homonym activity name,
- the candidate original activity name,
- a set of representative process variants. Each variant is an ordered window: up to {W} activities BEFORE the center, the CENTER activity (an occurrence of the homonym OR of the candidate), and up to {W} activities AFTER. A single `<START>` or `<END>` marks a case boundary when the window reaches the beginning or end of the case. These variants are cluster representatives of the contexts in which the homonym and the candidate occur, so together they summarize the typical surroundings of both.

### How to Decide
1. Read the variants to see where in the process the homonym and the candidate occur - their surrounding activities and their position relative to `<START>` / `<END>`.
2. Judge whether the candidate plausibly plays the SAME process role as the homonym - i.e., whether it could be one of the distinct real activities that the homonym label merges - based on compatible surrounding context and the semantic sense of the two names.
3. Keep the candidate if it is a plausible genuine original of the homonym. Remove it only when it clearly does NOT belong: a different process position, unrelated surroundings, AND no semantic link.
4. When the evidence is genuinely mixed or unclear, lean toward KEEPING.

### Constraints
- Judge ONLY this single (homonym, candidate) pair.
- Base the decision on the provided variants and the two activity names; do not invent context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{"response": true}    -> the candidate IS a genuine original of the homonym (keep it)
{"response": false}   -> the candidate is NOT a genuine original (remove it)
"""

USER_PROMPT_STEP7 = """### Task
Decide whether the candidate original activity is genuinely one of the real activities merged into the given homonym, using the representative process variants below. If it clearly does not belong, it should be removed.

### Input Data
- Homonym activity: "{HOMONYM}"
- Candidate original activity: "{CANDIDATE}"
- Representative process variants (each = up to {W} activities before -> CENTER (an occurrence of the homonym or the candidate) -> up to {W} activities after; a single `<START>`/`<END>` marks a case boundary):
{VARIANTS}

### Steps
1. From the variants, infer where in the process the homonym and the candidate occur and what typically surrounds each.
2. Decide whether the candidate plausibly occupies the same process role as the homonym (could be one of the activities the homonym merges).
3. Keep if plausible; remove only if it clearly does not belong. When unclear, keep.

### Output
Return ONLY the JSON object: {"response": true} to keep, or {"response": false} to remove.
"""


# ==========================================================================
# Window 추출 + 클러스터링 (대표 variant 뽑기용)
# ==========================================================================
def build_windows(current_df, org_list, res_s6, W,
                  case_col='case_id', time_col='timestamp', act_col='activity',
                  start_tok='<START>', end_tok='<END>'):
    base = current_df[current_df[act_col].isin(org_list)].sort_values([case_col, time_col])
    case_seq = base.groupby(case_col)[act_col].agg(list)
    occ = defaultdict(list)
    for cid, seq in case_seq.items():
        for i, a in enumerate(seq):
            occ[a].append((cid, i))
    def windows_for(a):
        c = Counter()
        for cid, i in occ.get(a, []):
            seq = case_seq[cid]; L = len(seq)
            left  = list(seq[max(0, i - W):i])
            if i - W < 0:                              # 케이스 시작에 닿으면 <START> 한 번만
                left = [start_tok] + left
            right = list(seq[i + 1:i + W + 1])
            if i + W >= L:                             # 케이스 끝에 닿으면 <END> 한 번만
                right = right + [end_tok]
            c[tuple(left + [seq[i]] + right)] += 1
        return c
    return {key: {a: windows_for(a) for a in [key] + list(values)}
            for key, values in res_s6.items()}


def _to_matrix(counter):
    docs, wins = [], []
    for win, f in counter.items():
        d = dict(Counter(win))
        for _ in range(f):
            docs.append(d); wins.append(win)
    X = DictVectorizer(sparse=True).fit_transform(docs)     # raw 카운트 (TF-IDF 없음)
    return X, wins


def cluster_reps(counter, k_min, k_max, random_state=42):
    """merged window Counter → KMeans(silhouette 최적 k) → 각 클러스터 centroid 최근접 window(대표).
       클러스터 불가(occurrence 부족 등)하면 빈출 window 로 대체. 대표 window 문자열 리스트 반환."""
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
        closest = mem[np.argmin(dist[mem, c])]             # centroid 최근접 = 대표
        reps.append((int(len(mem)), ' → '.join(wins[closest])))
    reps.sort(key=lambda x: -x[0])                          # 큰 클러스터부터
    return [w for _, w in reps]                             # occ/cluster#/sil 없이 대표 window 만


# ==========================================================================
# Run: (homonym, candidate) 쌍마다 대표 variant 로 LLM 판단 → 아니면 value 제외
# ==========================================================================
def run_step7(llm, model_, llm_repetition, current_df, res_s6, org_list,
              W=5, k_min=5, k_max=20,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    print(f">>> Running Step 7 (pair judgment via cluster variants, x{llm_repetition})")
    wlen = 2 * W + 1
    system_content = SYSTEM_PROMPT_STEP7.replace("{WLEN}", str(wlen)).replace("{W}", str(W))
    results = build_windows(current_df, org_list, res_s6, W=W,
                            case_col=case_col, time_col=time_col, act_col=act_col)
    step7_output = {}
    for key, values in tqdm(res_s6.items(), desc="Step 7"):
        values = list(values)
        kept = []
        for idx, v in enumerate(values):
            # homonym 은 original 이 2개 이상이어야 성립 → 남은 후보를 다 합격시켜도 2개 못 채우면
            #   이 key 는 어차피 삭제되므로 나머지 판단 스킵 (토큰 절약)
            if len(kept) + (len(values) - idx) < 2:
                break
            merged = results[key][key] + results[key][v]   # key 주변 + value 주변 window
            reps = cluster_reps(merged, k_min=k_min, k_max=k_max)
            variants_text = "\n".join(f"- {r}" for r in reps)
            user_prompt = (USER_PROMPT_STEP7
                           .replace("{WLEN}", str(wlen))
                           .replace("{W}", str(W))
                           .replace("{HOMONYM}", str(key))
                           .replace("{CANDIDATE}", str(v))
                           .replace("{VARIANTS}", variants_text))
            prompt = [{"role": "system", "content": system_content},
                      {"role": "user", "content": user_prompt}]
            yes = 0
            for _ in range(llm_repetition):
                result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
                if result['response']:                     # True=original 맞음(keep) / False=아님(remove)
                    yes += 1
            if yes * 2 >= llm_repetition:                  # 과반 true(동점 포함) → keep
                kept.append(v)
        if len(kept) >= 2:                                 # original 2개 미만 key 제외
            step7_output[key] = kept
    print(f"    - remaining homonyms: {len(step7_output)}")
    return step7_output
