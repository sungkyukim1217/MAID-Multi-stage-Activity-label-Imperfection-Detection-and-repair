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
- **Synonymous Labels**: two or more DIFFERENT label strings recording the SAME activity — a different but equivalent term, a different word order, an abbreviation or expansion, or a paraphrase. Being interchangeable names for one step, they play the SAME role in the process: whichever name is used, the work being done is the same and the surrounding steps serve the same purpose.
- **Process variant**: a window around ONE occurrence of the label — up to {W} activities before -> the CENTER (the label itself) -> up to {W} after; a single `<START>` or `<END>` marks a case boundary. Several representative windows are shown per label, so together they describe where that label typically sits.
- **How to read a label's role from the variants**: read the surrounding steps as context and work out what role the label plays in the process — which part of the work it carries out, and what the steps around it are doing. That inferred role is what you compare across the two labels.
- **Neighbour names are unreliable as strings**: the surrounding activities carry the same imperfection, so ONE real step may appear under SEVERAL different neighbour names. Do not require identical neighbour strings — interpret what each neighbour DENOTES and compare the roles at that level.
- **A word-level difference is a synonym only when the differing words are equivalent terms** ("Verify Stock" / "Check Stock"). If the difference carries information — a different value in the same slot ("Escalate to Level 2" vs "Level 3"), or a word present on one side only ("Pack Order" vs "Pack Order for pickup") — the two labels are different activities.
- **Distorted labels (NOT synonymous)**: character-level typos / OCR corruptions of one another — the SAME words, only misspelled ("Close Ticket" / "Cloze Ticekt", or a case mutation "CLose TIcket"). A synonym uses DIFFERENT wording for the same activity; a distortion just corrupts the spelling of one wording.
- **Instance-specific noise (NOT synonymous)**: one label is another plus an ID, code, timestamp, or resource name ("Assign ticket" vs "Assign ticket#4471-agent12").

### Input
- The activity pair to judge.
- Representative process variants centered on each label of the pair.

### How to Decide
1. From the variants of label A, infer the role A plays in the process — which part of the work it carries out, read from the steps around it.
2. From the variants of label B, infer its role the same way.
3. Compare the two roles, matching the neighbours by what they denote rather than by their strings, and weigh that against what the two names mean.
4. Answer true when the evidence supports that the two labels record one and the same activity.
5. Answer false when they clearly do not: their roles cover different parts of the work with no plausible overlap, or the difference between their names carries information rather than merely rewording.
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
Decide whether the two activity labels below are synonymous — two names for the SAME activity — by comparing the role each plays in the process, read from their representative process variants.

### Input Data
- Activity pair to judge:
  A: "{ACT_A}"
  B: "{ACT_B}"
- Process variants centered on A "{ACT_A}" (each = up to {W} activities before -> "{ACT_A}" -> up to {W} after; a single `<START>`/`<END>` marks a case boundary):
{VARIANTS_A}
- Process variants centered on B "{ACT_B}":
{VARIANTS_B}

### Steps
1. From A's variants, infer what role A plays in the process — which part of the work it carries out, read from the steps around it.
2. From B's variants, infer its role the same way.
3. Compare the two roles, matching neighbours by what they denote rather than by their strings, together with what the two names mean.
4. Answer true if they record one and the same activity; answer false only if they clearly belong to different activities. When borderline, answer true.

### Output
Return ONLY the JSON object: { "response": true } or { "response": false }.
"""


# ==========================================================================
# Context / occurrence windows / representative variants
# ==========================================================================
def build_context(current_df, case_col='case_id', time_col='timestamp', act_col='activity'):
    """Prepare case_seq (activity sequence per case) and occ (activity -> [(case_id, index), ...])."""
    base = current_df.sort_values([case_col, time_col])
    case_seq = base.groupby(case_col)[act_col].agg(list)
    occ = defaultdict(list)
    for cid, seq in case_seq.items():
        for i, a in enumerate(seq):
            occ[str(a)].append((cid, i))
    return case_seq, occ


def _win(activity, case_seq, occ, W, start_tok='<START>', end_tok='<END>'):
    """One window per occurrence: up to W activities before and after; a window touching a case
       boundary gets a single START / END token."""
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
        for _ in range(f):                                  # replicate by frequency -> weights the common windows
            docs.append(d); wins.append(win)
    X = DictVectorizer(sparse=True).fit_transform(docs)
    return X, wins


def cluster_reps(counter, k_max=10, k_min=2, random_state=42):
    """Window counter -> KMeans (k chosen by silhouette score) -> the centroid-nearest window of
       each cluster as its representative. Frequencies are deliberately NOT attached to the
       representatives, so the model reads the flow rather than counting occurrences.
       Falls back to the k_max most frequent windows when clustering is not possible.
       At most k_max windows are returned."""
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
        closest = mem[np.argmin(dist[mem, c])]              # nearest to the centroid = the representative
        reps.append((int(len(mem)), ' -> '.join(map(str, wins[closest]))))
    reps.sort(key=lambda x: -x[0])                          # largest cluster first
    return [w for _, w in reps][:k_max]


def _fmt(reps):
    return "\n".join(f"- {r}" for r in reps) if reps else "  (none)"


# ==========================================================================
# Run: judge every pair on representative process variants -> drop the pairs answered False
# ==========================================================================
def run_step5(llm, model_, current_df, res_s4, W=5, k_max=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    """For every pair of res_s4 (pair list), present the representative process variants of both
       activities (windows of +/- W activities, at most k_max of them) to the LLM and let it decide
       whether the two labels are synonymous. This escalates the evidence from the aggregated
       control flow of step 4 to concrete execution contexts. Pairs answered False are dropped.
       Returns: list[list[str]] - the surviving pairs"""
    print(">>> Running Step 5 (LLM pair judgment on process variants)")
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
        if res.get('response') is True:                      # keep only the pairs answered True
            kept.append([a, b])
    print(f"    - pairs: {len(res_s4):,} -> {len(kept):,}")
    return kept
