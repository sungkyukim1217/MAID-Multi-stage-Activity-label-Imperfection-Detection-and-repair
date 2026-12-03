







import json, warnings
import numpy as np
from tqdm import tqdm
from util import llm_gen
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
warnings.filterwarnings('ignore')


# ==========================================================================
# Prompt  (entanglement arbitration: among candidates that list one another as originals,
#          select EVERY genuine umbrella)
# ==========================================================================
SYSTEM_PROMPT_STEP11 = """### Role
You are a Process Mining Data Analyst. A HOMONYM is a single activity label that secretly merges SEVERAL distinct real-world activities under one broad name. You are given a GROUP of candidate homonyms that are ENTANGLED: some of them list others in the group as their own original activities. That is contradictory - a genuine homonym's originals should be ordinary activities, not other homonyms. Using each candidate's process variants, decide WHICH of these candidates are genuine over-broad homonyms (umbrellas) and which are not. Return the list of the genuine ones - it may be one, several, or all of them.

### Key Concepts
- Homonym (umbrella): a broad label whose role is OVER-BROAD - across its occurrences it spans several distinct positions/contexts because it merges several activities.
- The candidates are entangled because at least one lists another as an original; a genuine homonym should not have another genuine homonym as its original, so the entanglement must be resolved by deciding which are truly umbrellas.
- A candidate that is NOT a genuine umbrella is either a specific constituent of one that IS, or simply a normal activity mislabeled as a homonym.
- Two candidates that do not directly reference each other may still be in the same group (linked through a third); judge each ON ITS OWN merits - several of them can be genuine at once (e.g., two real umbrellas that merely share a constituent).
- Process variant: an ordered activity sequence of a real case; shows WHERE and HOW BROADLY a candidate occurs (its predecessors/successors and position).

### Input
- The full list of the log's activity labels (for understanding the overall process/domain).
- The entangled group; for EACH candidate: its name, its current original activities, and its representative process variants (grouped by how many times it occurs per case).

### How to Decide
1. From the full activity list, understand the overall process/domain the log records.
2. For each candidate, read its process variants to judge whether its role is genuinely OVER-BROAD (an umbrella spanning several distinct positions/contexts) or actually specific (fitting a single position).
3. Return EVERY candidate that is a genuine over-broad homonym. Leave out candidates that are specific (a part that fits inside another) or that are not really over-broad.
4. It is valid to return one, several, or all candidates. When a candidate is genuinely borderline, lean toward including it (keep).

### Constraints
- Return names copied EXACTLY from the given group; never invent labels.
- Base the decision solely on the provided variants and activity names; do not invent context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{"response": ["genuine homonym 1", "genuine homonym 2"]}   -> the genuine umbrellas among the group (one or more)
{"response": []}                                            -> none of them is a genuine homonym
"""

USER_PROMPT_STEP11 = """### Task
The candidate homonyms below are entangled (some list others as their original activities). Using their process variants, decide which of them are genuine over-broad homonyms (umbrellas). Return the list of the genuine ones - one, several, or all.

### Input Data
- All activity labels in the log (for understanding the overall process/domain):
{ACTIVITY_LIST}
- Entangled candidate homonyms (each: name, its current originals, and its process variants):
{GROUP_BLOCK}

### Steps
1. Use the full activity list to understand the overall process the log records.
2. For each candidate, judge from its process variants whether it is genuinely over-broad (umbrella) or actually specific.
3. Return every genuine umbrella; leave out the ones that are specific or not really homonyms. Several can be genuine at once. When borderline, keep.

### Output
Return ONLY the JSON object: {"response": ["<genuine homonym>", ...]} (or [] if none).
"""


# ==========================================================================
# Clustering / medoid  (same set representation and silhouette-based k as step 10)
# ==========================================================================
def _cluster_medoids(grp, docs, k_max=5, n_init=30, rs=42):
    """Cluster the set-of-activities vectors `docs` with KMeans (k chosen by silhouette score) and
       return the medoid (centroid-nearest) case id of each cluster, largest cluster first."""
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
    """Medoid cases per occurrence-count bucket of H (the first min_occ_levels buckets are always
       included)."""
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
# Entangled groups (connected components): keys that appear in one another's original lists
# ==========================================================================
def _dedup(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def _components(res):
    """Link P and Q undirected whenever either appears in the other's original list, and return the
       connected components (the entangled groups)."""
    keys = set(res)
    adj = {k: set() for k in keys}
    for p in keys:
        for q in res[p]:
            if q in keys and q != p:                       # a homonym key listed as another's original
                adj[p].add(q); adj[q].add(p)
    seen, comps = set(), []
    for k in keys:
        if k in seen:
            continue
        comp, stack = set(), [k]
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x); seen.add(x)
            stack.extend(adj[x] - comp)
        comps.append(comp)
    return comps


# ==========================================================================
# Group arbitration (LLM): pick EVERY genuine homonym of the group
# ==========================================================================
def _arbitrate_group(llm, model_, members, res, case_seq, case_set, act_list_json, vparams):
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
    resp = result.get('response')
    if isinstance(resp, str):
        resp = [resp]
    if not isinstance(resp, list):
        resp = []
    return [w for w in resp if w in members]               # only names that exist in the group


# ==========================================================================
# Run: resolve key-in-value entanglements by per-group LLM arbitration (several winners allowed)
#   winners = the genuine homonyms: kept, but removed from one another's original lists
#   losers  = the rest: key and originals deleted (a loser label kept inside a winner's list stays,
#             as an ordinary constituent)
def run_step11(llm, model_, current_df, res_s10,
               coverage=0.95, max_occ=10, k_max=5, n_init=30, min_occ_levels=2,
               act_col='activity', case_col='case_id', time_col='timestamp', rs=42):
    """Resolve the entanglements in res_s10 where a homonym key sits inside another homonym's
       original list. Each connected group is handed to the LLM as a whole, and the model names
       every genuine umbrella among them.
       - winners: kept, with the other winners removed from their original lists
       - losers:  key and originals dropped (a loser label already listed under a winner stays)
       Returns: res_s11 = {homonym: [originals...]}."""

    print(">>> Running Step 11 (LLM entanglement arbitration over connected candidate groups)")
    org_list = current_df[act_col].astype(str).unique()                         # every label of the log
    d = current_df[current_df[act_col].isin(org_list)].sort_values([case_col, time_col])
    case_seq = {cid: list(s) for cid, s in d.groupby(case_col)[act_col].agg(list).items()}
    case_set = {cid: set(s) for cid, s in case_seq.items()}
    act_list_json = json.dumps(sorted({str(a) for a in org_list}), ensure_ascii=False)
    vparams = dict(coverage=coverage, max_occ=max_occ, k_max=k_max,
                   n_init=n_init, min_occ_levels=min_occ_levels, rs=rs)

    res = {k: list(v) for k, v in res_s10.items()}        # leave res_s10 untouched
    n_groups = n_removed = 0

    for group in _components(res):
        if len(group) < 2:                                 # not entangled
            continue
        winners = _arbitrate_group(llm, model_, group, res, case_seq, case_set, act_list_json, vparams)
        if not winners:                                    # empty / invalid answer -> fall back to the
            winners = [max(group, key=lambda m: (len(res.get(m, [])), m))]
        wset = set(winners)
        losers = group - wset
        for m in losers:                                   # loser: drop key and originals
            res.pop(m, None)
            n_removed += 1
        for w in winners:                                  # winner: drop the other winners from its list
            res[w] = _dedup([v for v in res[w] if v not in wset])
        n_groups += 1

    res11 = {k: _dedup(v) for k, v in res.items()}
    res11 = {k: v for k, v in res11.items() if len(v) >= 2}   # a key needs 2+ originals
    print(f"    - groups arbitrated: {n_groups:,}  |  keys removed: {n_removed:,}  |  homonyms: {len(res11):,}  |  candidate originals: {sum(len(v) for v in res11.values()):,}")
    return res11
