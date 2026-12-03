import json
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_DISTORTED_STEP3 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE cluster of activity labels that are spelling-similar (from an upstream step). The cluster may contain SEVERAL distinct activities mixed together, each appearing as a correctly-spelled CANONICAL form plus zero or more DISTORTED (typo / OCR-corrupted) variants of it. For each distinct activity in the cluster, identify its canonical form and the distorted variants that corrupt it, and return a mapping { canonical -> [distorted, ...] }.

### Key Concepts
- **Canonical form**: the correctly-spelled, well-formed version of an activity label — the intended, undistorted spelling (correct characters, standard capitalization, correct spacing).
- **Distorted label**: a character-level corruption (typo / OCR fault) of a canonical form — the SAME word(s), only misspelled. Corruption types (one OR MORE may co-occur): case mutation, character omission, insertion, transposition, or substitution (QWERTY-neighbor / visually-similar). A distortion never changes the actual words, only their spelling.
- A single cluster can contain MULTIPLE activities. Example: ["Close Ticket", "Cloze Ticket", "Close Ticekt", "Assign Ticket", "Asssign Ticket", "AssignTicket"] holds two — "Close Ticket" (canonical) with distortions "Cloze Ticket", "Close Ticekt"; and "Assign Ticket" (canonical) with distortions "Asssign Ticket", "AssignTicket".
- **Synonymous Labels (Semantic Equivalence) — NOT a distortion**: labels naming the SAME activity with DIFFERENT wording — an equivalent term, different word order, or an abbreviation / paraphrase ("Close Ticket" vs "Mark Issue Resolved"). A label plus a real qualifier ("Restart server" vs "Restart server - emergency") is likewise a different activity. Never list such a label as a distorted variant.
- **Polluted Labels (Mutable Qualifiers) — NOT a distortion**: one label is another plus instance-specific noise — IDs, codes, timestamps, or resource names, usually next to a delimiter ("Assign ticket" vs "Assign ticket#4471-agent12"). The extra text is appended data, not a corrupted character.
- **Word-level differences**: a distortion corrupts the spelling of a word; it does not add, drop, or replace a whole word. Two labels are DIFFERENT activities when one has a word the other lacks ("Pack Order" vs "Pack Partial Order"), when a word is exchanged for a different term ("Verify Stock" vs "Verify Batch"), or when a word appears in another grammatical form ("Pack Order" vs "Packing Order"). Those are deliberate changes of wording, not slips. A corrupted word, by contrast, is still a DISTORTION even when the damage makes it resemble something else: the corrupted form may happen to coincide with an existing word, may lose one or two characters at its edge or merge into its neighbour ("ack Order" <- "Pack Order", "PackO rder" <- "Pack Order"), and may fall on a short token, code, or abbreviation, where a single altered character already makes it unrecognisable. Ask which of the two the difference looks like: a deliberate rewording, or a random keyboard / OCR slip.

### Input
- A JSON list of activity label strings (one cluster).

### How to Decide
1. Partition the cluster into families: labels that are the same activity up to character-level distortion belong to one family (identical words after correcting typos).
2. In each family, pick the CANONICAL form = the correctly-spelled label (a valid, undistorted spelling; among case-only variants pick the conventional capitalization). The remaining family members are its DISTORTED variants.
3. Map canonical -> list of its distorted variants.
   - **Anti-Acronym Bias**: do NOT assume ALL-CAPS strings are valid; an ALL-CAPS string can itself be a distortion.

### Constraints
- Output a family ONLY IF it has BOTH a canonical AND at least one distorted variant.
- If a family's canonical form is present but has NO distorted variant in the cluster, DROP it (do not output it).
- If a family has distorted-looking labels but NO correctly-spelled canonical present in the cluster, DROP them (do not output them).
- Never output the same label as both a canonical and a distorted, and never list one distorted under two canonicals.
- Never pair labels that are synonyms or polluted variants of each other (see Key Concepts); only character-level corruptions count.
- Use ONLY labels that appear in the input cluster, copied EXACTLY (preserve casing / spacing / punctuation). Never invent labels.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" mapping each canonical to the list of its distorted variants:
{ "response": { "Close Ticket": ["Cloze Ticket", "Close Ticekt"], "Assign Ticket": ["Asssign Ticket", "AssignTicket"] } }
If nothing qualifies, return { "response": {} }.
"""

USER_PROMPT_DISTORTED_STEP3 = """
### Task
For the activity-label cluster below, find each distinct activity's canonical (correctly-spelled) form and its distorted (typo / OCR) variants, and return { canonical -> [distorted, ...] }. Exclude any canonical that has no distorted variant, and any distorted labels that have no canonical present.

### Input Data
- Activity label cluster:
{DISTORTED_STEP3_INPUT}

### Steps
1. Group labels that are the same activity up to character-level typos.
2. In each group, choose the canonical = the correctly-spelled form; the rest are its distorted variants.
3. Keep a group ONLY if it has a canonical AND at least one distorted variant; drop incomplete groups.

### Output
Return ONLY the JSON object: { "response": { "<canonical>": ["<distorted>", ...], ... } }, using labels copied EXACTLY from the input. If none qualify, return { "response": {} }.
"""


# ==========================================================================
# Reconciliation: clean the LLM mapping against the input cluster
#   (an entry survives only if it has BOTH a canonical and at least one distorted variant)
# ==========================================================================
def _reconcile3(mapping, labels):
    """Clean the LLM mapping against the labels of the input cluster:
       - both the canonical and each distorted variant must exist in the cluster (drops
         hallucinated labels)
       - a distorted variant must differ from its canonical, must not be another canonical key,
         and must not be claimed twice
       - a canonical left with no distorted variant is dropped (nothing to repair)
       Returns: {canonical: [distorted, ...]}"""
    if not isinstance(mapping, dict):
        return {}
    valid = set(labels)
    canons = [c for c in mapping if c in valid]        # keep only canonicals that exist in the cluster
    canon_set = set(canons)
    used, out = set(), {}
    for canon in canons:
        dists = mapping[canon]
        if not isinstance(dists, list):
            dists = [dists]
        kept = []
        for d in dists:
            if d in valid and d != canon and d not in canon_set and d not in used:
                kept.append(d); used.add(d)
        if kept:                                        # emit only when canonical + at least one variant
            out[canon] = kept
    return out


# ==========================================================================
# Run: extract the canonical <-> distorted mapping per cluster, then merge across clusters
# ==========================================================================
def run_step3(llm, model_, res_s2):
    """Extract the canonical <-> distorted mapping from every cluster of res_s2
       (the step-2 clusters, list[list[str]]) with the LLM.
       A cluster may hold several activities, so one cluster can yield several entries; a label
       with no counterpart (a canonical without variants, or variants without their canonical)
       is left out.
       Returns: {canonical: [distorted, ...]} - merged over all clusters."""
    print(">>> Running Step 3 (LLM canonical <-> distorted mapping within each cluster)")
    result_map = {}
    for cluster in tqdm(res_s2, desc="Step 3"):
        labels = list(dict.fromkeys(cluster))           # de-duplicate, preserving order
        if len(labels) < 2:                             # too small to hold a canonical/variant pair
            continue
        user_prompt = USER_PROMPT_DISTORTED_STEP3.replace(
            "{DISTORTED_STEP3_INPUT}", json.dumps(labels, ensure_ascii=False, indent=2))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_DISTORTED_STEP3},
                  {"role": "user", "content": user_prompt}]
        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        mapping = _reconcile3(result.get('response', {}), labels)
        for canon, dists in mapping.items():            # merge across clusters (union under the same canonical)
            cur = result_map.setdefault(canon, [])
            for d in dists:
                if d not in cur:
                    cur.append(d)
    print(f"    - families: {len(result_map):,}  |  distorted variants: {sum(len(v) for v in result_map.values()):,}")
    return result_map
