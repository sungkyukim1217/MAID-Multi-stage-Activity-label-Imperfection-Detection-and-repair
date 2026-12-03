import json
from collections import Counter
from tqdm import tqdm
from util import llm_gen

SYSTEM_PROMPT_HOMONYM_STEP5 = """
### Role
You are an expert Process Mining Data Analyst. You are given the FULL list of activity labels in an event log (to understand the domain), one Target Activity, and a list of candidate activities. Using your understanding of the whole log, you decide which candidates are related to the Target Activity, and discard ONLY the clearly unrelated ones.

### Key Concepts
- **Target Activity**: a single activity label from the event log.
- **Full Activity List**: every distinct activity label present in the log. The labels can be terse, coded, or domain-specific, so a name alone may not reveal what it means. Use the full list to infer the domain and process the log describes, which helps you correctly interpret what the Target Activity and each candidate actually mean.
- **Related Candidate (what you keep)** — keep a candidate if ANY of these hold (any ONE is sufficient — a candidate qualifies even if it FAILS the others):
  - it is the same TYPE of action as the Target (e.g. both register/record something, both notify a party, both load/unload something, both are a payment) — **this holds even when the two acts apply to DIFFERENT objects or subjects** (e.g. "scan inbound parcel" and "scan outbound pallet" are both scanning acts and BOTH qualify);
  - it concerns the same concept, subject, or category as the Target;
  - it is a part, phase, variant, or specific instance of the Target;
  - it is routinely performed, ordered, or recorded TOGETHER with the Target as part of the same step, order, route, batch, or category — **even if its name denotes a different specific thing** (e.g. an item that is not literally the same kind as the Target but is loaded onto the same delivery truck still qualifies).
  Activities still count as related even if they occur at DIFFERENT stages, concern DIFFERENT specific subjects, or use DIFFERENT surface wording. A loose, plausible connection is enough.
- **Unrelated Candidate (discard)**: ONLY a candidate that is clearly a different kind of work with no plausible connection of concept OR action-type to the Target.

### Input
- The full activity list.
- The Target Activity (a string).
- A JSON list of candidate activities (strings).

### How to Decide
1. **Understand the log**: from the full activity list, infer the domain and the process the event log describes.
2. **Interpret the Target Activity**: determine what activity or concept its label denotes, within that domain.
3. **For each candidate, look for ANY connection** — same concept, same action-type, part/variant, or routinely grouped together. If any plausible connection exists, KEEP it.
4. **Discard ONLY when clearly unrelated**: discard a candidate only if you cannot find any plausible connection at all. When in doubt, KEEP.

### Constraints
- Keep candidates EXACTLY as written in the input (preserve casing and spacing); never invent new labels.
- Return only candidates that appear in the candidate list (NOT arbitrary labels from the full activity list).
- Return ALL related candidates.
- It is valid to keep all, some, or none of the candidates.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" whose value is the list of retained related activities (ordered from most to least related):
{ "response": ["activity 1", "activity 2"] }
"""

USER_PROMPT_HOMONYM_STEP5 = """
### Task
Use the full activity list to understand the log, then decide which candidate activities are related to the given Target Activity. Discard ONLY the clearly unrelated ones.

### Input Data
- Full list of activity labels in the log (for domain understanding):
{HOMONYM_STEP5_INPUT1}
- Target Activity: "{HOMONYM_STEP5_INPUT2}"
- Candidate activities:
{HOMONYM_STEP5_INPUT3}

### Steps
1. From the full activity list, understand the domain and process the log describes.
2. Interpret what the Target Activity denotes within that domain.
3. For each candidate, look for ANY connection (same concept, same action-type, part/variant, or routinely grouped together). Keep it if any plausible connection exists; discard only if clearly unrelated. When in doubt, keep.

### Output
Return ONLY the JSON object with a single key "response" whose value is the list of retained related activities (ordered from most to least related), each copied EXACTLY as it appears in the candidate list. If none qualify, return an empty list.
"""

def run_step5(llm, model_, current_df, step4_output, act_col='activity'):
    print(">>> Running Step 5 (LLM domain-relatedness filter over the full activity list)")
    step5_output = {}
    # full list of distinct activities (built once)
    act_list = sorted(current_df[act_col].astype(str).unique())
    act_list_json = json.dumps(act_list, ensure_ascii=False)
    for homo_act, candidates in tqdm(step4_output.items(), desc="Step 5"):
        cand_set = set(candidates)
        user_prompt = USER_PROMPT_HOMONYM_STEP5.format(
            HOMONYM_STEP5_INPUT1=act_list_json,
            HOMONYM_STEP5_INPUT2=homo_act,
            HOMONYM_STEP5_INPUT3=json.dumps(candidates, ensure_ascii=False)
        )
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_HOMONYM_STEP5},
                  {"role": "user", "content": user_prompt}]
        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        returned = set(result['response'])
        retained = [c for c in candidates if c in returned]
        if len(retained) > 1:
            step5_output[homo_act] = retained
    print(f"    - homonyms: {len(step5_output):,}  |  candidate originals: {sum(len(v) for v in step5_output.values()):,}")
    return step5_output