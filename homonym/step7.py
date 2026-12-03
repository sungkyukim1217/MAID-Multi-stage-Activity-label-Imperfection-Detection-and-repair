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
- For one (homonym, candidate) pair you receive the homonym activity name, the candidate original activity name, and two sets of representative process variants:
  - HOMONYM variants: windows centered on the homonym - each shows the activities around one occurrence of the homonym;
  - CANDIDATE variants: windows centered on the candidate - each shows the activities around one occurrence of the candidate.
- Each variant is an ordered window: up to {W} activities before -> the CENTER (an occurrence of the homonym or the candidate) -> up to {W} after; a single `<START>` or `<END>` marks a case boundary. These are cluster representatives summarizing the typical surroundings of each.

### How to Decide
1. Read the HOMONYM variants to see where in the process the homonym occurs, and the CANDIDATE variants to see where the candidate occurs - their surrounding activities and their position relative to `<START>` / `<END>`.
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
- Process variants centered on the HOMONYM "{HOMONYM}" (each = up to {W} activities before -> "{HOMONYM}" -> up to {W} after; a single `<START>`/`<END>` marks a case boundary):
{HOMONYM_VARIANTS}
- Process variants centered on the CANDIDATE "{CANDIDATE}" (each = up to {W} activities before -> "{CANDIDATE}" -> up to {W} after):
{CANDIDATE_VARIANTS}

### Steps
1. From the HOMONYM variants and the CANDIDATE variants, infer where each occurs and what typically surrounds it.
2. Decide whether the candidate plausibly occupies the same process role as the homonym (could be one of the activities the homonym merges).
3. Keep if plausible; remove only if it clearly does not belong. When unclear, keep.

### Output
Return ONLY the JSON object: {"response": true} to keep, or {"response": false} to remove.
"""


# ==========================================================================
# Context / occurrence windows / clustering  (self-contained: windows are taken per case group)
# ==========================================================================
def build_context(current_df, org_list, case_col='case_id', time_col='timestamp', act_col='activity'):
    """After filtering to org activities: case_seq (activity order per case),
       occ (activity -> occurrence positions), act_cases (activity -> the cases holding it)."""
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
    """One window per occurrence of the activity inside the allowed cases: up to W activities
       before and after; a window touching a case boundary gets a single START / END token."""
    c = Counter()
    for cid, i in occ.get(activity, []):
        if cid not in allowed:
            continue
        seq = case_seq[cid]; L = len(seq)
        left  = list(seq[max(0, i - W):i])
        if i - W < 0:                                  # touches the case start -> one <START>
            left = [start_tok] + left
        right = list(seq[i + 1:i + W + 1])
        if i + W >= L:                                 # touches the case end   -> one <END>
            right = right + [end_tok]
        c[tuple(left + [seq[i]] + right)] += 1
    return c


def _to_matrix(counter):
    docs, wins = [], []
    for win, f in counter.items():
        d = dict(Counter(win))
        for _ in range(f):
            docs.append(d); wins.append(win)
    X = DictVectorizer(sparse=True).fit_transform(docs)     # raw counts (no TF-IDF)
    return X, wins


def cluster_reps(counter, k_min, k_max, random_state=42):
    """Window counter -> KMeans (k chosen by silhouette score) -> the centroid-nearest window of
       each cluster, as its representative.
       Empty input gives []; when clustering is not possible, the most frequent windows are used."""
    if not counter:
        return []
    X, wins = _to_matrix(counter)
    n = X.shape[0]
    hi = min(k_max, n - 1)                                  # k must not exceed the occurrence count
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
        if len(mem) == 0:                                  # skip empty clusters (argmin would fail)
            continue
        closest = mem[np.argmin(dist[mem, c])]             # nearest to the centroid = representative
        reps.append((int(len(mem)), ' → '.join(wins[closest])))
    reps.sort(key=lambda x: -x[0])                          # largest cluster first
    return [w for _, w in reps]


def _dedup(seq):
    """Drop duplicate window strings, preserving order."""
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def pair_variants(H, O, case_seq, occ, act_cases, W, k_min, k_max):
    """Representative variants of a (homonym H, candidate O) pair, kept CASE-PARTITIONED.
       H side = [H-centred representatives of cases holding only H] + [H-centred representatives of
                cases where H and O co-occur];  O side = the mirror image for O.
       Each group is clustered separately and the representatives are then concatenated."""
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
# Run: judge each (homonym, candidate) pair on H-centred / O-centred representatives -> drop if not
# ==========================================================================
def run_step7(llm, model_, current_df, res_s6,
              W=5, k_min=5, k_max=20,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    print(">>> Running Step 7 (LLM role match on variant windows, per (H, O) pair)")
    wlen = 2 * W + 1
    system_content = SYSTEM_PROMPT_STEP7.replace("{WLEN}", str(wlen)).replace("{W}", str(W))
    org_list = current_df[act_col].astype(str).unique()
    case_seq, occ, act_cases = build_context(current_df, org_list,
                                             case_col=case_col, time_col=time_col, act_col=act_col)
    step7_output = {}
    for key, values in tqdm(res_s6.items(), desc="Step 7"):
        values = list(values)
        kept = []
        for idx, v in enumerate(values):
            # a homonym needs 2+ originals: if accepting every remaining candidate still cannot
            #   reach 2, this key is dropped anyway -> skip the rest (saves tokens)
            if len(kept) + (len(values) - idx) < 2:
                break
            h_reps, o_reps = pair_variants(key, v, case_seq, occ, act_cases, W, k_min, k_max)
            user_prompt = (USER_PROMPT_STEP7
                           .replace("{WLEN}", str(wlen))
                           .replace("{W}", str(W))
                           .replace("{HOMONYM}", str(key))
                           .replace("{CANDIDATE}", str(v))
                           .replace("{HOMONYM_VARIANTS}", _fmt(h_reps))
                           .replace("{CANDIDATE_VARIANTS}", _fmt(o_reps)))
            prompt = [{"role": "system", "content": system_content},
                      {"role": "user", "content": user_prompt}]
            result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            if result['response']:                         # True = genuine original (keep)
                kept.append(v)
        if len(kept) >= 2:                                 # a key needs 2+ originals
            step7_output[key] = kept
    print(f"    - homonyms: {len(step7_output):,}  |  candidate originals: {sum(len(v) for v in step7_output.values()):,}")
    return step7_output
