import json
from itertools import combinations
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_SYNONYM_STEP1 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given the COMPLETE list of activity labels of one event log. Your job is to CLUSTER the labels so that each cluster gathers labels that plausibly denote the SAME real-world activity under different names (Synonymous Labels). It is far worse to miss a genuine synonym than to include an extra label, so cluster generously.

### Key Concepts
- **Synonymous Labels**: two or more DIFFERENT label strings recording the SAME activity — a different but equivalent term, a different word order, an abbreviation or expansion, or a paraphrase. Being interchangeable names for one step, they play the SAME role in the process: whichever name is used, the work being done is the same and the surrounding steps serve the same purpose.
- **A word-level difference is a synonym only when the differing words are equivalent terms** ("Verify Stock" / "Check Stock"). If the difference carries information — a different value in the same slot ("Escalate to Level 2" vs "Level 3"), or a word present on one side only ("Pack Order" vs "Pack Order for pickup") — the two labels are different activities.
- **Distorted labels (NOT synonymous)**: character-level typos / OCR corruptions of one another — the SAME words, only misspelled ("Close Ticket" / "Cloze Ticekt", or a case mutation "CLose TIcket"). A synonym uses DIFFERENT wording for the same activity; a distortion just corrupts the spelling of one wording.
- **Instance-specific noise (NOT synonymous)**: one label is another plus an ID, code, timestamp, or resource name ("Assign ticket" vs "Assign ticket#4471-agent12").
- A cluster is meaningful only with 2 or more labels; a label with no synonym partner simply does not appear in any cluster.
- **Overlapping clusters are allowed**: a label may belong to MORE THAN ONE cluster when it is plausibly synonymous with several different groups that are not synonymous with each other. Since this is a broad candidate pass, place such a label in EVERY cluster it plausibly belongs to instead of committing to one.

### Input
- A JSON list of ALL activity label strings in the log.

### How to Decide
1. Read the whole list first to understand the process domain and the naming conventions used in this log.
2. For each label, normalize its meaning mentally: what activity does it actually denote, ignoring word order, phrasing, and abbreviation style?
3. Put two labels in the SAME cluster if they denote the same activity under different wording. Keep them APART if the difference carries information rather than merely rewording.
4. INCLUDE a label when it is genuinely borderline; only exclude it when it clearly denotes a different activity.
5. A cluster may contain more than two labels when several names describe one activity.
6. If a label plausibly fits SEVERAL groups, put it in ALL of them (clusters may overlap) rather than choosing one.

### Constraints
- Use ONLY labels from the given list, copied EXACTLY (preserve casing, spacing, punctuation). Never invent, translate, or normalize a label.
- A label MAY appear in several clusters (overlapping clusters are allowed), but never twice within the SAME cluster.
- Do NOT output clusters of size 1; omit labels that have no synonym partner.
- Do NOT output two identical clusters.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" whose value is a LIST OF CLUSTERS; each cluster is a list of synonymous labels. Clusters may overlap (a label can appear in several clusters):
{ "response": [ ["label a", "label b"], ["label b", "label c", "label d"] ] }
If no synonyms exist at all, return { "response": [] }.
"""

USER_PROMPT_SYNONYM_STEP1 = """
### Task
Cluster the activity labels below so that each cluster gathers labels denoting the SAME activity under different names (synonyms). This is a broad candidate-generation pass: when a label is genuinely borderline, include it rather than leave it out.

### Input Data
- All activity labels in the log:
{SYNONYM_STEP1_INPUT}

### Steps
1. Read the whole list to understand the process domain and this log's naming conventions.
2. Decide, for each label, which activity it denotes regardless of word order, phrasing, or abbreviation.
3. Group labels denoting the same activity; keep apart labels whose difference carries information rather than merely rewording.
4. Put a label that plausibly fits several groups into ALL of them, and drop clusters that end up with a single label.

### Output
Return ONLY the JSON object: { "response": [ ["<label>", "<label>", ...], ... ] }, using labels copied EXACTLY from the input list. If nothing qualifies, return { "response": [] }.
"""


# ==========================================================================
# Reconciliation: clean the LLM clusters against the input labels (overlap permitted)
# ==========================================================================
def _reconcile(raw, labels):
    """- drop labels absent from the input (hallucinations)
       - a label MAY belong to several clusters; only duplicates within one cluster are removed
       - drop clusters of size < 2 and de-duplicate identical clusters
       Returns: list[list[str]]"""
    valid, out, seen_cl = set(labels), [], set()
    if not isinstance(raw, list):
        return out
    for cl in raw:
        if not isinstance(cl, list):
            continue
        keep, inner = [], set()                       # de-duplicate within this cluster only
        for x in cl:
            if isinstance(x, str) and x in valid and x not in inner:
                inner.add(x); keep.append(x)
        if len(keep) > 1:
            sig = frozenset(keep)                     # guard against emitting the same cluster twice
            if sig not in seen_cl:
                seen_cl.add(sig); out.append(keep)
    return out


# ==========================================================================
# Run: LLM synonym clustering (overlap permitted) -> within-cluster pairs
# ==========================================================================
def run_step1(llm, model_, current_df, act_col='activity'):
    """Hand the log's complete set of distinct activities to the LLM in ONE call and let it form
       candidate synonym clusters, then expand every cluster into its unordered 2-combinations and
       merge them into a single pair list. This is the only stage that can ADD candidates: every
       later step only removes, so the recall reached here is the ceiling of the pipeline.
       Returns: list[list[str]] - [[a, b], ...]"""
    print(">>> Running Step 1 (LLM clustering of the full label list -> within-cluster pairs)")
    labels = sorted(current_df[act_col].astype(str).unique())
    print(f"    - unique activities: {len(labels):,}  |  all pairs would be {len(labels)*(len(labels)-1)//2:,}")

    user_prompt = USER_PROMPT_SYNONYM_STEP1.replace(
        "{SYNONYM_STEP1_INPUT}", json.dumps(labels, ensure_ascii=False, indent=2))
    prompt = [{"role": "system", "content": SYSTEM_PROMPT_SYNONYM_STEP1},
              {"role": "user", "content": user_prompt}]
    result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
    clusters = _reconcile(result.get('response', []), labels)

    pairs, seen = [], set()
    for cl in clusters:
        for a, b in combinations(cl, 2):
            key = frozenset((a, b))
            if key not in seen:
                seen.add(key); pairs.append([a, b])

    sizes = [len(c) for c in clusters] or [0]
    n_labels = len({x for cl in clusters for x in cl})
    print(f"    - clusters: {len(clusters):,}  |  size max {max(sizes)} / mean {sum(sizes)/len(sizes):.1f}"
          f"  |  labels covered: {n_labels:,}")
    print(f"    - within-cluster pairs: {len(pairs):,}")
    return pairs
