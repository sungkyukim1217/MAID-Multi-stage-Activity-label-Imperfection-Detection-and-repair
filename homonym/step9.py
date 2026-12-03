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
# Prompts  (calibrate the log's specificity baseline from the originals, then judge whether H
#           is over-broad against that baseline; if not, remove the key)
# ==========================================================================
SYSTEM_PROMPT_STEP9 = """### Role
You are a Process Mining Data Analyst. A HOMONYM is a single activity label that secretly merges several distinct real-world activities under one name. How specific an activity label is EXPECTED to be varies from one event log to another - so you must NOT judge H's label specificity in the absolute. Instead, use the candidate ORIGINAL activities - their labels TOGETHER WITH the process roles/contexts they occupy - to calibrate the level of specificity a normal activity label carries IN THIS LOG. Then, against that calibrated baseline, look at H's process role/context (read together with its label) and decide whether H really behaves like a homonym. If, by this log's own standard, H does NOT look like a homonym, output false to remove it.

### Key Concepts
- Original activity: a normal, properly-specific activity for this log. The originals - their NAMES and their PROCESS ROLES/CONTEXTS together - define the SPECIFICITY BASELINE: how granular a single activity is in this log, and how tightly a label corresponds to one process role.
- Homonym H: a label that merges several distinct activities, so - relative to this log's normal granularity - its process role is OVER-BROAD: it spans several of the roles the originals occupy and cannot be reduced to one specific activity.
- Label specificity is RELATIVE: a label that looks generic in one log may be perfectly specific in another. Judge specificity only against the baseline set by the originals, NEVER from the label in the absolute.
- Two sources of meaning: LEXICAL (what the name implies) and BEHAVIORAL (what the process variants reveal - predecessors/successors, workflow stage). Use both, but anchor "how specific should this be" to the originals' baseline.

### Input
- The candidate homonym H.
- H's OWN representative process variants (windows centered on H).
- For EACH candidate original, its OWN representative process variants (windows centered on that original).
- Each variant is an ordered window: up to {W} activities before -> the CENTER (an occurrence of H or an original) -> up to {W} after; a single `<START>` or `<END>` marks a case boundary.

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

USER_PROMPT_STEP9 = """### Task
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


def homonym_variants(H, originals, case_seq, occ, act_cases, W, k_min, k_max):
    """H-centred representative variants.
       = [H-centred representatives of cases holding H and NONE of the originals]
       + [H-centred representatives of cases where H co-occurs with at least ONE original]
       (each group clustered separately, then concatenated)"""
    cases_H = act_cases.get(H, set())
    cases_any_O = set()
    for o in originals:
        cases_any_O |= act_cases.get(o, set())
    H_only = cases_H - cases_any_O
    H_both = cases_H & cases_any_O
    return _dedup(cluster_reps(_win(H, H_only, case_seq, occ, W), k_min, k_max)
                + cluster_reps(_win(H, H_both, case_seq, occ, W), k_min, k_max))


def original_variants(H, O, case_seq, occ, act_cases, W, k_min, k_max):
    """O-centred representative variants for one original O.
       = [O-centred representatives of cases holding O but not H]
       + [O-centred representatives of cases where H and O co-occur]
       (each group clustered separately, then concatenated)"""
    cases_H = act_cases.get(H, set())
    cases_O = act_cases.get(O, set())
    O_only = cases_O - cases_H
    O_both = cases_O & cases_H
    return _dedup(cluster_reps(_win(O, O_only, case_seq, occ, W), k_min, k_max)
                + cluster_reps(_win(O, O_both, case_seq, occ, W), k_min, k_max))


def _fmt(reps, indent=""):
    return "\n".join(f"{indent}- {r}" for r in reps) if reps else f"{indent}  (none)"


# ==========================================================================
# Run: judge each homonym against the specificity baseline set by its originals -> keep only the
# ==========================================================================
def run_step9(llm, model_, current_df, res_s8,
              W=10, k_min=5, k_max=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    print(">>> Running Step 9 (LLM key validation by specificity calibration against the originals)")
    wlen = 2 * W + 1
    system_content = SYSTEM_PROMPT_STEP9.replace("{WLEN}", str(wlen)).replace("{W}", str(W))
    org_list = current_df[act_col].astype(str).unique()
    case_seq, occ, act_cases = build_context(current_df, org_list,
                                             case_col=case_col, time_col=time_col, act_col=act_col)
    step9_output = {}
    for H, originals in tqdm(res_s8.items(), desc="Step 9"):
        originals = list(originals)
        h_reps = homonym_variants(H, originals, case_seq, occ, act_cases, W, k_min, k_max)
        # one variant block per original
        blocks = []
        for o in originals:
            o_reps = original_variants(H, o, case_seq, occ, act_cases, W, k_min, k_max)
            blocks.append(f'Candidate original "{o}" (variants centered on "{o}"):\n{_fmt(o_reps, indent="  ")}')
        user_prompt = (USER_PROMPT_STEP9
                       .replace("{WLEN}", str(wlen)).replace("{W}", str(W))
                       .replace("{HOMONYM}", str(H))
                       .replace("{ORIGINALS}", json.dumps(originals, ensure_ascii=False))
                       .replace("{HOMONYM_VARIANTS}", _fmt(h_reps))
                       .replace("{ORIGINAL_BLOCKS}", "\n\n".join(blocks)))
        prompt = [{"role": "system", "content": system_content},
                  {"role": "user", "content": user_prompt}]

        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        if result['response']:                             # True = genuine homonym (keep)
            step9_output[H] = originals
    print(f"    - homonyms: {len(step9_output):,}  |  candidate originals: {sum(len(v) for v in step9_output.values()):,}")
    return step9_output
