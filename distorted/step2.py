import json
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_DISTORTED_STEP2 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given a GROUP of activity labels that an upstream step flagged as roughly spelling-similar (grouped by string edit distance). Because that grouping used a LOOSE distance threshold, a single group can mix together labels that are actually DIFFERENT activities. Your job is to PARTITION the group into clusters so that each cluster contains only labels that are character-level DISTORTIONS of one and the same underlying (canonical) activity label.

### Key Concepts
- **Distorted Labels (Character-Level Corruption) — YOUR TARGET**: A label is a distortion when it is a mechanical typo / OCR corruption of a canonical form. The corruption may consist of ONE OR MORE character-level errors — it is NOT limited to a single character, and several may co-occur in one label. Error types include:
  - **Case Mutation**: same spelling, different capitalization ("Open" / "open" / "OPEN").
  - **Character Omission**: one or more missing characters ("Invoce", "Invce" <- "Invoice").
  - **Character Insertion**: one or more extra characters ("Innvoice", "Invooice" <- "Invoice").
  - **Character Transposition**: adjacent characters swapped ("Ivnoice" <- "Invoice").
  - **Character Substitution**: characters replaced by QWERTY-neighbor or visually / OCR-similar ones ("Invoicr", "1nvo1ce" <- "Invoice").
  These may combine — e.g., "edcision permittng" <- "decision permitting" (a transposition AND an omission across two words).
- Two other imperfection patterns can look superficially similar. They are described so you do NOT mistake them for distortion — labels related in these ways belong to DIFFERENT clusters:
- **Synonymous Labels (Semantic Equivalence) — NOT a distortion**: Labels that name the SAME activity with DIFFERENT wording — a different but equivalent term, different word order, or an abbreviation / paraphrase ("Close Ticket" vs "Mark Issue Resolved"; "Esc. to L2" vs "Escalate to Level 2"). A distortion corrupts the spelling of ONE wording; a synonym uses ANOTHER wording. Also here: a label plus a real qualifier that changes its scope or urgency ("Restart server" vs "Restart server - emergency") is a different activity, not a typo.
- **Polluted Labels (Mutable Qualifiers) — NOT a distortion**: One label is another plus instance-specific noise — IDs, codes, timestamps, or resource names, usually next to a delimiter ("Assign ticket" vs "Assign ticket#4471-agent12"). The extra text is appended data, not a corrupted character.
- **Word-level differences**: a distortion corrupts the spelling of a word; it does not add, drop, or replace a whole word. Two labels are DIFFERENT activities when one has a word the other lacks ("Pack Order" vs "Pack Partial Order"), when a word is exchanged for a different term ("Verify Stock" vs "Verify Batch"), or when a word appears in another grammatical form ("Pack Order" vs "Packing Order"). Those are deliberate changes of wording, not slips. A corrupted word, by contrast, is still a DISTORTION even when the damage makes it resemble something else: the corrupted form may happen to coincide with an existing word, may lose one or two characters at its edge or merge into its neighbour ("ack Order" <- "Pack Order", "PackO rder" <- "Pack Order"), and may fall on a short token, code, or abbreviation, where a single altered character already makes it unrecognisable. Ask which of the two the difference looks like: a deliberate rewording, or a random keyboard / OCR slip.

### Input
- A JSON list of activity label strings (one group).

### How to Decide
1. For each label, mentally normalize it by correcting obvious character-level typos to recover the intended sequence of words.
2. Put two labels in the SAME cluster if and only if they normalize to the SAME canonical form (identical words, differing only by character-level corruption).
3. Put labels that normalize to DIFFERENT word sequences into DIFFERENT clusters (they are different activities).
4. A label that shares its canonical form with no other label in the group forms its own SINGLETON cluster.
   - **Anti-Acronym Bias**: do NOT assume ALL-CAPS strings are valid acronyms / proper nouns; an ALL-CAPS string can itself be a distortion. Apply the checks equally.

### Constraints
- The output clusters MUST be a PARTITION of the input: every input label appears in EXACTLY ONE cluster; never drop, duplicate, merge-away, or invent a label.
- Preserve each label EXACTLY as written (casing, spacing, punctuation).
- Base clustering on the labels only; do not invent external context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" whose value is a list of clusters; each cluster is a list of input labels that are distortions of one shared canonical form:
{ "response": [ ["label a", "label b"], ["label c"] ] }
"""

USER_PROMPT_DISTORTED_STEP2 = """
### Task
Partition the activity-label group below into clusters, where each cluster contains ONLY labels that are character-level DISTORTIONS (one or more typos / OCR faults) of one and the same canonical activity. If labels in the group belong to different activities (differ by an actual word, not just a typo), put them in separate clusters.

### Input Data
- Activity label group:
{DISTORTED_STEP2_INPUT}

### Steps
1. Normalize each label by correcting character-level typos to recover its intended words.
2. Cluster labels that normalize to the SAME canonical form; separate those that normalize to different forms.
3. Keep singletons for labels with no distortion partner. Apply the Anti-Acronym Bias rule.

### Output
Return ONLY the JSON object with the single key "response" mapping to a list of clusters (each a list of input labels copied EXACTLY). The clusters must partition the input: every label appears in exactly one cluster.
"""


# ==========================================================================
# Reconciliation: force the LLM clusters to be an exact partition of the input labels
# ==========================================================================
def _reconcile(raw, labels):
    """Clean the LLM clusters against the input labels:
       - drop labels absent from the input (hallucinations); keep each label only in the first
         cluster it appears in (no double assignment)
       - restore any input label left out by the model as its own singleton cluster
       -> the result is guaranteed to be an exact partition of the input."""
    valid, seen, out = set(labels), set(), []
    for cl in raw:
        if not isinstance(cl, list):
            continue
        keep = [x for x in cl if x in valid and x not in seen]
        seen.update(keep)
        if keep:
            out.append(keep)
    for x in labels:                    # restore omitted labels as singletons
        if x not in seen:
            out.append([x]); seen.add(x)
    return out


# ==========================================================================
# Run: split each group into distortion sub-clusters with the LLM
# ==========================================================================
def run_step2(llm, model_, res_s1):
    """Partition each group of res_s1 (list of sets = the step-1 groups) with the LLM.
       Every resulting cluster holds character-level distortions of one canonical form.
       Step-1 groups may overlap, so a label already placed in a cluster is withheld from every
       later group: each activity ends up in exactly ONE cluster (no overlap).
       Post-processing: clusters of size 1 (no distortion partner) are dropped.
       Returns: list of clusters (list[list[str]]) - distortion families with 2+ members."""
    print(">>> Running Step 2 (LLM sub-clustering of candidate groups into distortion families)")
    all_clusters, used = [], set()                  # used: labels already placed in a cluster
    for group in tqdm(res_s1, desc="Step 2"):
        labels = sorted(x for x in group if x not in used)      # withhold labels already placed
        if len(labels) <= 1:                        # nothing left to split
            continue
        user_prompt = USER_PROMPT_DISTORTED_STEP2.replace(
            "{DISTORTED_STEP2_INPUT}", json.dumps(labels, ensure_ascii=False, indent=2))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_DISTORTED_STEP2},
                  {"role": "user", "content": user_prompt}]
        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        for cl in _reconcile(result.get('response', []), labels):
            if len(cl) > 1:                         # drop singletons (no distortion partner)
                all_clusters.append(sorted(cl)); used.update(cl)

    all_clusters.sort(key=lambda c: (-len(c), c[0]))            # largest family first (deterministic order)
    print(f"    - distortion families: {len(all_clusters):,}  |  labels covered: {sum(len(c) for c in all_clusters):,}")
    return all_clusters
