import json
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_POLLUTED_STEP4 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE immutable boiler-plate ROOT (a fixed, meaningful activity name) and a list of candidate labels that all CONTAIN that root as a substring. Some candidates are the ROOT plus a mutable qualifier (genuine pollution); others merely contain the root but are actually a DIFFERENT activity. Return the list of candidates to DELETE — the ones that are NOT (root + a mutable qualifier).

### Key Concepts
- **Immutable boiler-plate ROOT**: the fixed, meaningful activity name (the key). It stays constant across a polluted family.
- **Mutable qualifier**: variable text that changes from instance to instance and ONLY further qualifies / tags the value — instance-specific data such as IDs, codes, resource names, or timestamps. It is attached before, after, or between the root words, usually next to a delimiter (`_`, `-`, `:`, `/`, `#`, `.`, `>`, or space) — e.g. for the root "Pack Order": "Pack Order_20240117T0910" (AFTER), "SRV07:Pack Order" (BEFORE), "Pack#4471 Order" (BETWEEN the root words). The position carries no meaning; only what the extra text IS matters. A genuinely polluted label = ROOT + mutable qualifier ONLY.
- **NOT pollution (these must be DELETED):**
  - The extra text is a MEANINGFUL word that changes or specializes the activity — e.g. root "Pack Order" vs "Pack Order - express" ("express") or "Pack Orderline" ("line"). That is a different activity, not instance noise.
  - The root appears only as part of a LARGER word or a different activity name — e.g. root "Pack Order" inside "Repack Order Batch".
  - Any candidate whose non-root remainder is real, meaningful content rather than a pure instance-specific qualifier.

### Input
- The root (boiler-plate) string.
- A JSON list of candidate labels that all contain the root.

### How to Decide
1. For each candidate, mentally remove the root text and inspect what REMAINS.
2. If the remainder is PURELY a mutable qualifier (delimiters + ID / code / resource name / timestamp), the candidate is genuine pollution → KEEP (do NOT list it).
3. If the remainder contains ANY meaningful word, or the root is only part of a larger word / different activity name, the candidate is NOT pollution → DELETE (list it).

### Constraints
- Return ONLY labels from the given candidate list, copied EXACTLY, that should be DELETED.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{ "response": ["label to delete 1", "label to delete 2"] }
If every candidate is genuine pollution (nothing to delete), return { "response": [] }.
"""

USER_PROMPT_POLLUTED_STEP4 = """
### Task
Given the immutable boiler-plate ROOT and the candidate labels that contain it, return the labels to DELETE — those where the extra text is NOT a mutable qualifier (i.e., a meaningful word or a different activity). Keep only ROOT + mutable-qualifier (ID / code / resource name / timestamp) pollution.

### Input Data
- Boiler-plate root: "{ROOT}"
- Candidate labels (all contain the root):
{CANDIDATES}

### Output
Return ONLY the JSON object: { "response": ["<label to delete>", ...] }, using labels copied EXACTLY from the candidate list. If nothing should be deleted, return { "response": [] }.
"""


# ==========================================================================
# Run: drop every variant that is not 'root + mutable qualifier' -> remove emptied roots
# ==========================================================================
def run_step4(llm, model_, res_s3):
    """For every root of res_s3 ({root: [variants]}), ask the LLM which variants are NOT of the
       form 'root + mutable qualifier' - typically a different activity carrying a meaningful
       extra word, or a label in which the root only occurs inside a larger word - and delete
       them. A root whose variant list is emptied is removed as well.
       This single guard is what closes the precision gap that plain containment leaves open.
       Returns: the filtered {root: [variants]} (res_s3 itself is left untouched)."""
    print(">>> Running Step 4 (LLM qualifier validation: drop variants whose remainder is a real word)")
    result = {}
    removed_total = 0
    for root, variants in tqdm(res_s3.items(), desc="Step 4"):
        variants = list(variants)
        if not variants:
            continue
        user_prompt = (USER_PROMPT_POLLUTED_STEP4
                       .replace("{ROOT}", str(root))
                       .replace("{CANDIDATES}", json.dumps(variants, ensure_ascii=False, indent=2)))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_POLLUTED_STEP4},
                  {"role": "user", "content": user_prompt}]
        res = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        resp = res.get('response', [])
        vset = set(variants)
        to_delete = {d for d in resp if d in vset} if isinstance(resp, list) else set()  # drop hallucinated labels
        kept = [v for v in variants if v not in to_delete]
        removed_total += len(variants) - len(kept)
        if kept:                                            # keep the root only if variants remain
            result[root] = kept
    print(f"    - roots: {len(result):,}  |  variants removed: {removed_total:,}  |  variants kept: {sum(len(v) for v in result.values()):,}")
    return result
