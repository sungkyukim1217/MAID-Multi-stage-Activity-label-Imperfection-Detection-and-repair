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
# Prompts  (step-7 style pairwise variants + a calibrated subset judgment)
#   For each (H, O) pair: is O a genuine constituent (subset) of the umbrella H? If not, drop O.
# ==========================================================================
# ===== BACKUP (kept for rollback: drop the trailing _ from the names and delete the active pair) =====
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


# ===== ACTIVE (the original with the repeated wording removed): used by run_step8 =====
SYSTEM_PROMPT_STEP8 = """### Role
You are a Process Mining Data Analyst. A HOMONYM is a single activity label that secretly merges several distinct real-world activities (its "originals") under one broad umbrella name. You are given ONE homonym H and ONE candidate original O proposed as one of the activities H merges. Decide whether O GENUINELY BELONGS to H - i.e., whether O is one of the specific activities that the umbrella label H stands for (a genuine constituent / subset of H). Judge comprehensively from the process roles/contexts of H and O AND their labels TOGETHER - never from the labels alone (a label is only a name for a real step, always weighed with the process role). Give O the benefit of the doubt - remove it only when it CLEARLY does not belong.

### Key Concepts
- Homonym H: a broad umbrella label merging several distinct activities; across its occurrences it covers SEVERAL roles/contexts.
- Candidate original O: a specific activity proposed to be one of H's merged constituents.
- Genuine constituent (subset): O is one of the specific activities the homonym stands for - O's process role/context is one that H ALSO covers (O fits within the set of roles H spans), and O's overall meaning (role + label together) is consistent with what H represents. O need NOT be a literal lexical specialization of H's name.
- You cannot judge a label's specificity in the absolute (it varies by log) - read O's and H's labels TOGETHER WITH their process roles/contexts. O should look like a specific sub-activity that the broader H could stand in for.
- Two sources of meaning: LEXICAL (the labels) and BEHAVIORAL (the process variants - surrounding flow / position). Use both TOGETHER; a compatible process role/context matters as much as the names.
- How to READ a process role/context from the variants: each variant is a window around ONE occurrence of the activity (the CENTER). Infer its role from (i) which activities typically PRECEDE and FOLLOW the center (its predecessors/successors), (ii) WHERE it sits relative to `<START>`/`<END>` (early / middle / late in the case), and (iii) which stage of the overall workflow those surroundings belong to. That inferred position-and-function IS the activity's role/context.

### Input
- For one (homonym, candidate) pair you receive the homonym activity name and the candidate original activity name.
- Representative process variants centered on the HOMONYM (the roles/contexts H covers).
- Representative process variants centered on the CANDIDATE (its role/context).
- Each variant is an ordered window: up to {W} activities before -> the CENTER (an occurrence of the homonym or the candidate) -> up to {W} after; a single `<START>` or `<END>` marks a case boundary.

### How to Decide
1. From the HOMONYM variants, read each window's surrounding activities (what PRECEDES and FOLLOWS H) and its position relative to `<START>`/`<END>` to infer which workflow role(s)/context(s) H covers - it may span several, since it merges activities. Also note what H's label broadly names.
2. From the CANDIDATE variants, infer O's process role/context the SAME way - from the activities that precede/follow O and where it sits in the case - and note what O's label names.
3. Judge comprehensively - the process roles/contexts AND the labels TOGETHER - whether O is a genuine constituent of H: does O's role/context fall within the roles H covers, and is O's overall meaning consistent with what H represents?
4. Keep O (true) if it genuinely belongs to H - a specific activity that the umbrella H stands for.
5. Remove O (false) only if it CLEARLY does not belong when role and label are weighed together: its process role/context is clearly not one that H covers AND its meaning has no plausible connection to H (plainly unrelated, or O is itself clearly as broad/umbrella as H). If O shares a genuine role/context with H (a partial one is fine), keep it - but a merely superficial or coincidental overlap is not enough on its own. A label/name difference by itself - with a compatible role - is not a reason to remove.
6. When the evidence is genuinely borderline or unclear, KEEP.

### Constraints
- Judge ONLY this single (homonym, candidate) pair.
- Base the decision on the provided variants and the two activity names; do not invent context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{"response": true}    -> O genuinely belongs to H (keep it)
{"response": false}   -> O does not belong to H (remove it)
"""

USER_PROMPT_STEP8 = """### Task
Decide whether the candidate original "{CANDIDATE}" genuinely belongs to the homonym "{HOMONYM}" - i.e., whether it is a specific activity that the umbrella label "{HOMONYM}" stands for (a genuine subset/constituent of it). Judge comprehensively from the process roles/contexts AND the labels TOGETHER. Give it the benefit of the doubt - remove it only when it clearly does not belong (a different part of the process, no plausible connection). If it shares even a partial role/context, keep it.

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
3. Judge - roles/contexts AND labels TOGETHER - whether O is a genuine constituent of H.
4. Answer true if O plausibly belongs (keep); answer false ONLY if it clearly does not - plainly unrelated, or clearly as broad/umbrella as H. When genuinely unclear or borderline, keep.

### Output
Return ONLY the JSON object: {"response": true} to keep, or {"response": false} to remove.
"""


# ==========================================================================
# Context / occurrence windows / clustering  (self-contained; identical to step 7)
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
    """Representative variants of a (homonym H, candidate O) pair, kept CASE-PARTITIONED (as in step 7).
       H side = [H-centred representatives of cases holding only H] + [H-centred representatives of
                cases where H and O co-occur];  O side = the mirror image for O."""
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
# Run: for every key, judge each value O as an (H, O) pair - "is O a constituent (subset) of H?"
#      If not, drop that O; a key left with fewer than 2 originals is dropped as well
# ==========================================================================
def run_step8(llm, model_, current_df, res_s7,
              W=10, k_min=5, k_max=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    print(">>> Running Step 8 (LLM constituent validation on wider variant windows, per (H, O) pair)")
    wlen = 2 * W + 1
    system_content = SYSTEM_PROMPT_STEP8.replace("{WLEN}", str(wlen)).replace("{W}", str(W))
    org_list = current_df[act_col].astype(str).unique()
    case_seq, occ, act_cases = build_context(current_df, org_list,
                                             case_col=case_col, time_col=time_col, act_col=act_col)
    res_s8 = {}
    for H, originals in tqdm(res_s7.items(), desc="Step 8"):
        originals = list(originals)
        kept = []
        for idx, o in enumerate(originals):
            # if accepting every remaining candidate still cannot reach 2, this key is dropped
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
            result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            if result['response']:                         # True = genuine constituent (keep)
                kept.append(o)
        if len(kept) >= 2:                                 # a key needs 2+ originals
            res_s8[H] = kept
    print(f"    - homonyms: {len(res_s8):,}  |  candidate originals: {sum(len(v) for v in res_s8.values()):,}")
    return res_s8
