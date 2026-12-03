import json
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_POLLUTED_STEP2 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE cluster of activity labels that an upstream step grouped as semantically similar. The cluster may contain SEVERAL distinct activities, each appearing as a fixed activity-name ROOT combined with a mutable qualifier (instance noise). Your job: find (or infer) the immutable boiler-plate ROOT of each Polluted activity in the cluster, and return the list of those clean roots.

### Key Concepts
- Three imperfection patterns can look superficially similar. You target ONLY Polluted Labels; the other two are described so you do NOT mistake them for pollution.
- **Polluted Labels (Mutable Qualifiers) — YOUR TARGET**: A label made of an immutable boiler-plate part (a fixed, meaningful activity name = the ROOT) plus a mutable qualifier (variable text that changes from instance to instance — IDs, codes, resource names, timestamps). The same fixed root recurs across labels, each carrying a different mutable qualifier. The qualifier may appear BEFORE, AFTER, or BETWEEN the root words, usually next to a delimiter (`_`, `-`, `:`, `/`, `#`, `.`, or space).
  **Telltale sign:** many distinct labels collapse to the SAME root once the mutable qualifier is removed.
- **Synonymous Labels (Semantic Equivalence) — NOT one polluted root**: Labels that differ by a MEANINGFUL word (not instance noise) are DIFFERENT activities, not one root plus a qualifier. Crucially, they are TWO SEPARATE roots — e.g. "Close Ticket" vs "Escalate Ticket" are two distinct activities. Do NOT merge them into a single root; treat each as its own root (and output each one that is polluted).
- **Distorted Labels (Character-Level Corruption) — NOT pollution**: A character-level typo / OCR fault of a canonical form (missing / extra / swapped / substituted character, or a case change). The difference is a corrupted character, not an appended instance-qualifier. Do NOT treat a typo as a mutable qualifier.
- **Clean Root (immutable boiler-plate)**: the fixed activity name that a group of polluted variants collapses to once the mutable qualifier is removed. It MAY or MAY NOT itself appear verbatim in the cluster — infer it either way.

### Input
- A JSON list of activity label strings (one cluster).

### How to Decide
1. Split the cluster into activities by their fixed root — the part that stays constant while only a qualifier varies. Labels that differ by a MEANINGFUL word belong to DIFFERENT roots.
2. For each activity whose labels carry a mutable qualifier (ID / code / resource name / timestamp attached at the start, end, or middle), determine its clean root = the immutable boiler-plate with the noise removed (infer it even if the bare form is not present).
3. Do NOT fabricate a root from labels whose only difference is a character-level typo (distortion). Do NOT merge two meaningfully-different activities into one root.
4. Return the list of clean roots — one per polluted activity. A cluster with several activities yields several roots.

### Constraints
- Output clean ROOT strings only. A root may be inferred (need not appear verbatim in the input).
- Do NOT output synonym or distortion artifacts as roots.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" whose value is the list of clean roots:
{ "response": ["clean root 1", "clean root 2"] }
If the cluster contains no pollution, return { "response": [] }.

**Example** — cluster ["Close Ticket_20240117T0910", "SRV07:Close Ticket", "Close#4471 Ticket", "Escalate Ticket", "Escalate Ticket-A77213"]:
- "Close Ticket" + "_<timestamp>" AFTER the root → polluted; root "Close Ticket" (inferred; bare form need not appear).
- "<resource>:" + "Close Ticket" — the qualifier sits BEFORE the root → same root "Close Ticket".
- "Close" + "#<id>" + " Ticket" — the qualifier sits BETWEEN the root words → still the same root "Close Ticket".
- "Escalate Ticket" + "-<code>" → polluted; root "Escalate Ticket".
- The last one differs from the others by a meaningful word ("Close" vs "Escalate") → TWO separate roots, not one.
- Output: { "response": ["Close Ticket", "Escalate Ticket"] }
"""

USER_PROMPT_POLLUTED_STEP2 = """
### Task
For the activity-label cluster below, find (or infer) the immutable boiler-plate ROOT of each Polluted activity and return the list of clean roots. A cluster may contain several distinct activities (several roots). Do not merge meaningfully-different activities into one root, and do not treat typos (distortions) as qualifiers.

### Input Data
- Activity label cluster:
{POLLUTED_STEP2_INPUT}

### Steps
1. Split the cluster into activities by their fixed root (labels differing only by a mutable qualifier share a root; labels differing by a meaningful word are different roots).
2. For each polluted activity, determine its clean root (immutable boiler-plate with the ID / code / resource / timestamp noise removed) — infer it even if the bare form is absent.
3. Skip character-level typos (distortions); do not invent roots from them.

### Output
Return ONLY the JSON object: { "response": ["<clean root>", ...] }. If no pollution is present, return { "response": [] }.
"""


# ==========================================================================
# Run: extract boiler-plate roots per cluster -> merge, de-duplicate, keep only roots
#      that occur verbatim as a label of the log
# ==========================================================================
def run_step2(llm, model_, res_s1, current_df, act_col='activity'):
    """Ask the LLM for the immutable boiler-plate root of every polluted activity in each
       cluster of res_s1 (the step-1 clusters, list[list[str]]).
       Roots from all clusters are merged and de-duplicated, then only those occurring verbatim
       as a label of current_df are kept, so every root the pipeline acts on is anchored in
       observed data rather than in the model's reconstruction of it.
       Returns: list[str] - the clean roots."""
    print(">>> Running Step 2 (LLM boiler-plate root extraction per cluster)")
    roots = []
    for cluster in tqdm(res_s1, desc="Step 2"):
        labels = list(dict.fromkeys(cluster))                # de-duplicate, preserving order
        if not labels:
            continue
        user_prompt = USER_PROMPT_POLLUTED_STEP2.replace(
            "{POLLUTED_STEP2_INPUT}", json.dumps(labels, ensure_ascii=False, indent=2))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_POLLUTED_STEP2},
                  {"role": "user", "content": user_prompt}]
        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        resp = result.get('response', [])
        if isinstance(resp, list):
            roots.extend(r for r in resp if isinstance(r, str) and r.strip())

    roots = list(dict.fromkeys(roots))                       # de-duplicate across clusters
    valid = set(current_df[act_col].astype(str).unique())    # labels that actually occur in the log
    roots = [r for r in roots if r in valid]
    print(f"    - boiler-plate roots: {len(roots):,} kept in log")
    return sorted(roots)
