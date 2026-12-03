import json
from tqdm import tqdm
from util import llm_gen
from synonym.step3 import get_pred_succ


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_SYNONYM_STEP6 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE cluster of activity labels that were grouped as SYNONYMOUS — supposedly different names recording the SAME activity — and, for each label, how often it occurs in the log together with its control-flow context (its predecessor and successor activities with frequencies and shares). The cluster may contain intruders: labels that record a DIFFERENT activity. Identify every label in the cluster that does NOT belong.

### Key Concepts
- **Synonymous Labels**: two or more DIFFERENT label strings recording the SAME activity — a different but equivalent term, a different word order, an abbreviation or expansion, or a paraphrase. Being interchangeable names for one step, they play the SAME role in the process: whichever name is used, the work being done is the same and the surrounding steps serve the same purpose.
- **Control-flow context**: for each label, its predecessors (activities directly preceding it) and successors (activities directly following it), each with a frequency and a share (pct) of that label's total incoming / outgoing flow. Only the highest-share neighbours are listed. Read them as context and work out what role the label plays in the process — which part of the work it carries out, and what the steps around it are doing. That inferred role is what you compare across labels.
- **How to read the occurrence count**: it tells you how much evidence a label carries. A frequent label gives a reliable picture of its role; a rare label may show only one or two neighbours, which is thin evidence — so do not exclude a rare label merely because its few neighbours differ from the rest. Counts also hint at the naming split: synonyms of one activity often divide its occurrences between them.
- **Neighbour names are unreliable as strings**: the surrounding activities carry the same imperfection, so ONE real step may appear under SEVERAL different neighbour names. Do not require identical neighbour strings — interpret what each neighbour DENOTES and compare the roles at that level.
- **A word-level difference is a synonym only when the differing words are equivalent terms** ("Verify Stock" / "Check Stock"). If the difference carries information — a different value in the same slot ("Escalate to Level 2" vs "Level 3"), or a word present on one side only ("Pack Order" vs "Pack Order for pickup") — the two labels are different activities.
- **Distorted labels (NOT synonymous)**: character-level typos / OCR corruptions of one another — the SAME words, only misspelled ("Close Ticket" / "Cloze Ticekt", or a case mutation "CLose TIcket"). A synonym uses DIFFERENT wording for the same activity; a distortion just corrupts the spelling of one wording.
- **Instance-specific noise (NOT synonymous)**: one label is another plus an ID, code, timestamp, or resource name ("Assign ticket" vs "Assign ticket#4471-agent12").

### Input
- The cluster: a JSON list of activity labels said to be synonymous.
- For each label of the cluster: its name, its occurrence count, and its top predecessors and successors with frequency and share (pct).

### How to Decide
1. For each label, read its predecessors and successors and infer what role it plays in the process.
2. Read the labels together and judge which activity the cluster as a whole is about — the role shared by most of its members, weighing the frequent labels more since they carry more evidence.
3. Return every label whose meaning or role clearly does NOT match that shared activity.
4. Keep a label (do not return it) when the evidence is thin or ambiguous — in particular when its occurrence count is low and its few neighbours cannot settle the question. Only name the labels that clearly stand apart.
5. Returning several labels is valid, and so is returning none when the whole cluster is coherent.

### Constraints
- Return names copied EXACTLY from the given cluster; never invent labels.
- Base the decision on the provided contexts and the label names; do not invent context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" holding the labels that are NOT synonymous with the rest:
{ "response": ["label a", "label b"] }   -> these do not belong
{ "response": [] }                        -> the whole cluster is coherent
"""

USER_PROMPT_SYNONYM_STEP6 = """
### Task
The activity labels below were grouped as synonyms of one another. Using their control-flow context to infer what role each label plays in the process, identify every label that does NOT belong — one that records a different activity from the rest.

### Input Data
- Cluster:
{CLUSTER}

- For each label: its occurrence count and its top predecessors / successors with frequency and share (pct):
{CONTEXT}

### Steps
1. For each label, read its predecessors and successors and infer what role it plays in the process.
2. Decide which activity the cluster as a whole is about, from the role most of its members share, giving more weight to labels with a high occurrence count.
3. Return the labels whose meaning or role clearly departs from that shared activity; keep the rest, including rare labels whose few neighbours are inconclusive.

### Output
Return ONLY the JSON object: { "response": ["<label>", ...] }, using labels copied EXACTLY from the cluster. Return { "response": [] } if every label belongs.
"""


# ==========================================================================
# Pairs -> clusters (overlap-permitting merge, then drop contained clusters)
# ==========================================================================
def merge_pairs(pairs):
    """[[a, b], ...] -> list of clusters.
       - overlap-permitting merge: groups sharing a node are NOT fused; the new node is added to
         every group that already holds one of its endpoints
       - a group properly contained in another is dropped ([A,B,C],[A,B] -> only [A,B,C])"""
    groups = []
    for a, b in pairs:
        a, b = str(a), str(b)
        hit = [g for g in groups if (a in g) or (b in g)]
        if hit:
            for g in hit:
                g.add(a); g.add(b)
        else:
            groups.append({a, b})

    uniq = []                                          # drop exact duplicates
    for g in groups:
        if g not in uniq:
            uniq.append(g)
    uniq.sort(key=len, reverse=True)                   # check the largest first
    kept = []
    for g in uniq:
        if not any(g < h for h in kept):               # drop proper subsets
            kept.append(g)
    return sorted((sorted(g) for g in kept), key=lambda g: (-len(g), g[0]))


# ==========================================================================
# Context payload (same format as step 4)
# ==========================================================================
def _top(flow, act, top_k):
    items = list(flow.get(act, {}).items())[:top_k]          # already sorted by pct, descending
    if not items:
        return "(none)"
    return ", ".join(f"{k} ({v['frequency']}, {v['pct']}%)" for k, v in items)


def _fmt_cluster_context(cluster, pf, sf, freq, top_k):
    """One block per cluster member: its name and occurrence count, then its pred / succ."""
    lines = []
    for a in cluster:
        a = str(a)
        lines.append(f'- "{a}"  (occurs {int(freq.get(a, 0))}x)')
        lines.append(f"    Predecessors: {_top(pf, a, top_k)}")
        lines.append(f"    Successors:   {_top(sf, a, top_k)}")
    return "\n".join(lines)


def _build_user_prompt(cluster, pf, sf, freq, top_k):
    return (USER_PROMPT_SYNONYM_STEP6
            .replace("{CLUSTER}", json.dumps(list(cluster), ensure_ascii=False, indent=2))
            .replace("{CONTEXT}", _fmt_cluster_context(cluster, pf, sf, freq, top_k)))


# ==========================================================================
# Run: merge pairs into clusters -> let the LLM name the non-synonym members -> remove them
# ==========================================================================
def run_step6(llm, model_, current_df, res_s5, top_k=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    """Merge res_s5 (pair list) into clusters, then present each cluster as a whole - every member
       with its occurrence count and its pred / succ context - and let the LLM name the members that
       are NOT synonyms of the rest. Judging the cluster jointly catches what pairwise decisions
       cannot: two labels may each be a defensible partner of a third while being incompatible with
       one another. A cluster left with fewer than two members is dropped.
       Returns: (refined list of clusters, {cluster index: [removed labels...]})"""
    print(">>> Running Step 6 (LLM cluster-level intruder removal after merging pairs)")
    clusters = merge_pairs(res_s5)
    print(f"    - pairs: {len(res_s5):,} -> clusters: {len(clusters):,}")
    pf, sf = get_pred_succ(current_df, case_col, time_col, act_col)
    freq = current_df[act_col].astype(str).value_counts()

    out, removed = [], {}
    for i, cluster in enumerate(tqdm(clusters, desc="Step 6")):
        cluster = list(dict.fromkeys(cluster))
        if len(cluster) < 2:
            continue
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_SYNONYM_STEP6},
                  {"role": "user", "content": _build_user_prompt(cluster, pf, sf, freq, top_k)}]
        res = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        resp = res.get('response', [])
        drop = {x for x in resp if isinstance(x, str) and x in set(cluster)} \
            if isinstance(resp, list) else set()
        kept = [x for x in cluster if x not in drop]
        if drop:
            removed[i] = sorted(drop)
        if len(kept) > 1:
            out.append(kept)

    n_removed = sum(len(v) for v in removed.values())
    print(f"    - clusters: {len(clusters):,} -> {len(out):,}  |  labels removed: {n_removed:,}")
    return out, removed
