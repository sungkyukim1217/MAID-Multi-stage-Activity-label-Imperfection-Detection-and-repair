import json
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Prompts  (pollution 정의는 polluted/step1_old.py 프롬프트 기반)
# ==========================================================================
SYSTEM_PROMPT_POLLUTED_STEP2 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE cluster of activity labels that an upstream step grouped as semantically similar. The cluster may contain SEVERAL distinct activities, each appearing as a fixed activity-name ROOT combined with a mutable qualifier (instance noise). Your job: find (or infer) the immutable boiler-plate ROOT of each Polluted activity in the cluster, and return the list of those clean roots.

### Key Concepts
Three imperfection patterns can look superficially similar. You target ONLY Polluted Labels; the other two are described so you do NOT mistake them for pollution.

1. **Polluted Labels (Mutable Qualifiers) — YOUR TARGET:**
   A label made of an immutable boiler-plate part (a fixed, meaningful activity name = the ROOT) plus a mutable qualifier (variable text that changes from instance to instance — IDs, codes, resource names, timestamps). The same fixed root recurs across labels, each carrying a different mutable qualifier. The qualifier may appear BEFORE, AFTER, or BETWEEN the root words, usually next to a delimiter (`_`, `-`, `:`, `/`, `#`, `.`, or space).
   **Telltale sign:** many distinct labels collapse to the SAME root once the mutable qualifier is removed.

2. **Synonymous Labels (Semantic Equivalence) — NOT one polluted root:**
   Labels that differ by a MEANINGFUL word (not instance noise) are DIFFERENT activities, not one root plus a qualifier. Crucially, they are TWO SEPARATE roots — e.g. "1e consult poliklinisch" vs "vervolgconsult poliklinisch" are two distinct activities. Do NOT merge them into a single root; treat each as its own root (and output each one that is polluted).

3. **Distorted Labels (Character-Level Corruption) — NOT pollution:**
   A character-level typo / OCR fault of a canonical form (missing / extra / swapped / substituted character, or a case change). The difference is a corrupted character, not an appended instance-qualifier. Do NOT treat a typo as a mutable qualifier.

- **Clean Root (immutable boiler-plate)**: the fixed activity name that a group of polluted variants collapses to once the mutable qualifier is removed. It MAY or MAY NOT itself appear verbatim in the cluster — infer it either way.

### Input
A JSON list of activity label strings (one cluster).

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

Example — cluster ["1e consult poliklinisch_20070724080000", "1e consult poliklinisch_20071022080000", "vervolgconsult poliklinisch", "vervolgconsult poliklinisch-20050207080000"]:
- "1e consult poliklinisch" + "_<timestamp>" → polluted; root "1e consult poliklinisch" (inferred; bare form need not appear).
- "vervolgconsult poliklinisch" + "-<timestamp>" → polluted; root "vervolgconsult poliklinisch".
- The two differ by a meaningful word ("1e consult" vs "vervolgconsult") → TWO separate roots, not one.
- Output: { "response": ["1e consult poliklinisch", "vervolgconsult poliklinisch"] }
"""

USER_PROMPT_POLLUTED_STEP2 = """
### Task
For the activity-label cluster below, find (or infer) the immutable boiler-plate ROOT of each Polluted activity and return the list of clean roots. A cluster may contain several distinct activities (several roots). Do not merge meaningfully-different activities into one root, and do not treat typos (distortions) as qualifiers.

### Input Data
Activity label cluster:
{POLLUTED_STEP2_INPUT}

### Steps
1. Split the cluster into activities by their fixed root (labels differing only by a mutable qualifier share a root; labels differing by a meaningful word are different roots).
2. For each polluted activity, determine its clean root (immutable boiler-plate with the ID / code / resource / timestamp noise removed) — infer it even if the bare form is absent.
3. Skip character-level typos (distortions); do not invent roots from them.

### Output
Return ONLY the JSON object: { "response": ["<clean root>", ...] }. If no pollution is present, return { "response": [] }.
"""


# ==========================================================================
# Run: 각 클러스터에서 boiler-plate root 추출 → 병합·중복제거 → current_df 존재분만
# ==========================================================================
def run_step2(llm, model_, res_s1, current_df, act_col='activity'):
    """res_s1 (step1 클러스터 리스트, list[list[str]])의 각 클러스터에서
       polluted 활동의 immutable boiler-plate root 를 LLM 으로 추출.
       모든 클러스터 병합 → 중복 제거 → current_df 에 실제 존재하는 root 만 남김.
       반환: list[str] — clean root 목록."""
    print(">>> Running Step 2 (polluted boiler-plate root extraction)")
    roots = []
    for cluster in tqdm(res_s1, desc="Step 2"):
        labels = list(dict.fromkeys(cluster))                # 순서 유지 중복 제거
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

    roots = list(dict.fromkeys(roots))                       # 클러스터 간 중복 제거
    valid = set(current_df[act_col].astype(str).unique())    # current_df 에 실제 존재하는 activity
    roots = [r for r in roots if r in valid]
    print(f"    - boiler-plate roots (in log): {len(roots)}")
    return sorted(roots)
