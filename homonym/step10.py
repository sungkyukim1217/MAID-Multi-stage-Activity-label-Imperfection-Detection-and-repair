import json, warnings
import numpy as np
from tqdm import tqdm
from util import llm_gen
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
warnings.filterwarnings('ignore')


# ==========================================================================
# Prompt  (substitution simulation: if replacing the homonym by its originals makes the process
#          variants more specific AND still coherent, it is a genuine homonym -> keep; else remove)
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
# Clustering / medoid  (same set representation and silhouette-based k as elsewhere)
# ==========================================================================
def _cluster_medoids(grp, docs, k_max=5, n_init=30, rs=42):
    """Cluster the set-of-activities vectors `docs` with KMeans (k chosen by silhouette score) and
       return the medoid (centroid-nearest) case id of each cluster, largest cluster first."""

    m = len(docs)
    X = DictVectorizer(sparse=True).fit_transform(docs)
    if m < 3:                                              # too small to split: one cluster, its medoid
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
    if best is None:                                       # no valid split -> one cluster (mean-nearest)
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
        medoid = mem[np.argmin(dist[mem, c])]              # nearest to the centroid = the medoid case
        reps.append((int(len(mem)), grp[int(medoid)]))
    reps.sort(key=lambda x: -x[0])                          # largest cluster first
    return [cid for _, cid in reps]


def _medoid_variants(H, case_seq, case_set, coverage=0.95, max_occ=10, k_max=5, n_init=30,
                     min_occ_levels=2, rs=42):
    """Medoid cases per OCCURRENCE-COUNT bucket of the homonym H.
       Buckets are visited in ascending occurrence count. The first min_occ_levels buckets (1x, 2x)
       are always included; after that the loop stops at whichever comes first:
       (1) cumulative cases >= coverage of all H-cases, or (2) occurrence count > max_occ.
       Buckets with occ >= 2 carry the direct evidence that one case holds several senses of H, so
       they are never cut away by the coverage rule.
       Returns: [(occ_count, [medoid case_id, ...]), ...] in ascending occ order."""
    occ = {cid: seq.count(H) for cid, seq in case_seq.items() if H in seq}   # occurrences of H per case
    if not occ:
        return []
    total = len(occ)
    cum = 0
    out = []
    for idx, k in enumerate(sorted(set(occ.values()))):
        if k > max_occ:                                    # beyond the occurrence cap -> stop
            break
        grp = [cid for cid, c in occ.items() if c == k]
        docs = [{a: 1 for a in case_set[cid] if a != H} for cid in grp]      # activity set minus H, one-hot
        out.append((k, _cluster_medoids(grp, docs, k_max=k_max, n_init=n_init, rs=rs)))
        cum += len(grp)
        # the first min_occ_levels buckets are always kept; the coverage cut applies after them
        if idx + 1 >= min_occ_levels and cum >= coverage * total:
            break
    return out


def _fmt_variants(buckets, case_seq):
    """List the process variant (activity order) of each medoid case, grouped by occurrence bucket."""
    blocks = []
    for k, cids in buckets:
        lines = [f"[homonym occurs {k}x]"]
        for cid in cids:
            lines.append(f"- {' -> '.join(map(str, case_seq[cid]))}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# ==========================================================================
# Run: validate every homonym by substitution simulation over medoid process variants
# ==========================================================================
def run_step10(llm, model_, current_df, res_s9,
               coverage=0.95, max_occ=10, k_max=5, n_init=30, min_occ_levels=2,
               act_col='activity', case_col='case_id', time_col='timestamp', rs=42):
    """Bucket the cases containing each homonym by how many times it occurs, cluster each bucket,
       and show the medoid cases as process variants to the LLM. The model simulates replacing every
       occurrence of the homonym by the best-fitting original and judges whether the variants become
       more specific while staying coherent. True keeps the key, False removes it.
       Returns: res_s10 = {homonym: [originals...]}."""
    print(">>> Running Step 10 (LLM substitution simulation over whole-case medoid variants)")
    org_list = current_df[act_col].astype(str).unique()                         # every label of the log
    d = current_df[current_df[act_col].isin(org_list)]                          # keep org activities only
    d = d.sort_values([case_col, time_col])
    case_seq = {cid: list(s) for cid, s in d.groupby(case_col)[act_col].agg(list).items()}  # time-ordered
    case_set = {cid: set(s) for cid, s in case_seq.items()}                     # activity sets, for clustering
    act_list_json = json.dumps(sorted({str(a) for a in org_list}), ensure_ascii=False)  # full activity list

    res_s10 = {}
    for H, originals in tqdm(res_s9.items(), desc="Step 10"):
        buckets = _medoid_variants(H, case_seq, case_set, coverage=coverage, max_occ=max_occ,
                                   k_max=k_max, n_init=n_init, min_occ_levels=min_occ_levels, rs=rs)
        if not buckets:                                    # no variants -> keep, conservatively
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
        if result.get('response'):                         # True = genuine homonym (keep)
            res_s10[H] = list(originals)
    print(f"    - homonyms: {len(res_s10):,}  |  candidate originals: {sum(len(v) for v in res_s10.values()):,}")
    return res_s10
