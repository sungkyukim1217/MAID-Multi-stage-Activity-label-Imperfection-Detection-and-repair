import json
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Step 4
#   The LLM is shown the log's complete activity list (with each label's occurrence count) next to
#   the current key/value family, and names the true canonical. If it names one of the variants,
#   key and variant are swapped; if it names a label from outside the family, that label is
#   promoted to key and the old key is demoted to a variant.
# ==========================================================================
SYSTEM_PROMPT_DISTORTED_STEP4 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given a group of activity labels that are all character-level variants (typos / OCR corruptions) of ONE underlying activity — a currently-assumed CANONICAL label plus its distorted variants — together with the COMPLETE list of activity labels in the event log. Decide which label is the TRUE canonical: the correctly-spelled, well-formed form of that activity. The currently-assumed canonical might itself be a distortion, and the true canonical may not be in the group at all but somewhere else in the log's activity list.

### Key Concepts
- **Canonical form**: the correctly-spelled, well-formed version of the activity label (correct characters, standard capitalization, correct spacing) as it would be written in this log's domain and language.
- **Distorted label**: a character-level corruption (typo / OCR fault) of the canonical — the SAME word(s), only misspelled (case mutation, character omission, insertion, transposition, or substitution).
- **The full activity list**, given with each label's occurrence count in the log, shows the domain, language and naming conventions of this log. Use it to recognise how this activity is normally spelled: the correct form of the group's activity is often already present in the log as its own label, while the group's current key may be a corrupted version of it.
- **Frequency is evidence**: a canonical form is what the process normally records, so it is usually FREQUENT, while each distortion is an accident and therefore RARE. When two candidates spell the same activity, the far more frequent one is much more likely to be the canonical, and a label occurring only a handful of times is unlikely to be the correct form of a frequent activity. Frequency is strong evidence but not proof — weigh it together with the spelling itself.
- **Word-level differences**: a distortion corrupts the spelling of a word; it does not add, drop, or replace a whole word. Two labels are DIFFERENT activities when one has a word the other lacks ("Pack Order" vs "Pack Partial Order"), when a word is exchanged for a different term ("Verify Stock" vs "Verify Batch"), or when a word appears in another grammatical form ("Pack Order" vs "Packing Order"). Those are deliberate changes of wording, not slips. A corrupted word, by contrast, is still a DISTORTION even when the damage makes it resemble something else: the corrupted form may happen to coincide with an existing word, may lose one or two characters at its edge or merge into its neighbour ("ack Order" <- "Pack Order", "PackO rder" <- "Pack Order"), and may fall on a short token, code, or abbreviation, where a single altered character already makes it unrecognisable. Ask which of the two the difference looks like: a deliberate rewording, or a random keyboard / OCR slip.

### Input
- The currently-assumed canonical label.
- Its distorted variants.
- The complete list of activity labels in the log, each with its occurrence count.

### How to Decide
1. Read the full activity list with its counts to understand the log's domain, language and spelling conventions, and to see which labels the process records often.
2. Read the group (assumed canonical + variants) and determine which activity it denotes.
3. Choose the label that spells that activity correctly. It may be the currently-assumed canonical, one of its variants, or another label from the activity list that is the correctly-spelled form of the SAME activity.
4. Weigh the spelling together with the counts: among candidates spelling the same activity, prefer the frequent one and be suspicious of a rare candidate proposed as the canonical of a frequent activity.
5. Choose a label from the activity list only when it denotes the SAME activity as the group — never one that differs by a whole word.
   - **Anti-Acronym Bias**: do NOT assume an ALL-CAPS label is a valid acronym; it can itself be a distortion.

### Constraints
- Return EXACTLY ONE label, copied EXACTLY, chosen from the assumed canonical, its variants, or the log's activity list. Never invent a label.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{ "response": "the true canonical label" }
"""

USER_PROMPT_DISTORTED_STEP4 = """
### Task
From the group below (a currently-assumed canonical and its distorted variants — all the SAME activity, differing only by typos), identify the TRUE canonical: the correctly-spelled form of that activity. It may be the assumed canonical, one of the variants, or another label from the log's activity list that spells the same activity correctly.

### Input Data
- All activity labels in the log with their occurrence counts (for the log's domain, language, conventions, and how often each is recorded):
{ACTIVITY_LIST}
- Currently-assumed canonical: "{KEY}"
- Distorted variants: {VALUES}

### Steps
1. Read the full activity list with its counts to see the domain, language and naming conventions of this log.
2. Read the group and determine which activity it denotes.
3. Judge each candidate — the assumed canonical, the variants, and any activity-list label denoting the SAME activity — on whether it is correctly spelled and well-formed, and how often it occurs.
4. Pick the single correctly-spelled one, favouring the frequent candidate over a rare one, applying the Anti-Acronym Bias rule and never choosing a label that differs by a whole word.

### Output
Return ONLY the JSON object: { "response": "<the true canonical label>" }, copied EXACTLY from the assumed canonical, its variants, or the activity list.
"""


def run_step4(llm, model_, res_s3, current_df, act_col='activity'):
    """Confirm the canonical of every family and swap it when the direction is wrong.
       Each family is shown to the LLM together with the log's complete activity list and each
       label's occurrence count, and the model names the true canonical:
         - if it names one of the variants, that variant and the current key are swapped
         - if it names a label from outside the family, that label becomes the key and the old
           key is demoted to a variant
       Returns: the updated {canonical: [distorted, ...]} (res_s3 itself is left untouched)."""
    print(">>> Running Step 4 (LLM canonical verification against the label frequency profile)")

    freq = current_df[act_col].astype(str).value_counts()
    acts = sorted(current_df[act_col].astype(str).unique())
    act_list_json = json.dumps({a: int(freq.get(a, 0)) for a in acts},
                               ensure_ascii=False, indent=2)          # {label: occurrence count in the log}
    valid = set(acts)

    corrected = {}
    swap_in_group = 0            # a variant was promoted to key
    swap_outside = 0             # a label from outside the family became the key
    for key, values in tqdm(res_s3.items(), desc="Step 4"):
        values = list(values)
        if values:
            user_prompt = (USER_PROMPT_DISTORTED_STEP4
                           .replace("{ACTIVITY_LIST}", act_list_json)
                           .replace("{KEY}", str(key))
                           .replace("{VALUES}", json.dumps(values, ensure_ascii=False)))
            prompt = [{"role": "system", "content": SYSTEM_PROMPT_DISTORTED_STEP4},
                      {"role": "user", "content": user_prompt}]
            res = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            canon = res.get('response')
            if isinstance(canon, str) and canon != key and canon in valid:   # accept only labels that exist in the log
                if canon in values:                       # (a) one of the variants is the true canonical
                    values = [v for v in values if v != canon] + [key]
                    key = canon
                    swap_in_group += 1
                else:                                     # (b) a label outside the family is the true canonical
                    values = values + [key]
                    key = canon
                    swap_outside += 1
        cur = corrected.setdefault(key, [])                                   # union the variant lists when two families end up on one key
        for v in values:
            if v != key and v not in cur:
                cur.append(v)
    print(f"    - families: {len(corrected):,}  |  canonical swaps: {swap_in_group:,} from variants, {swap_outside:,} from the activity list")
    return corrected
