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
- **Word-level differences**: a distortion corrupts the spelling of a word; it does not add, drop, or replace a whole word. If one label has a word the other lacks, or a word is replaced by a different word (including a different form of the same word), the two are different activities even when their edit distance is small — "Pack Order" vs "Pack Partial Order" (an added word), "Pack Order" vs "Packing Order" (a different word form), "Verify Stock" vs "Verify Batch" (a different word). This concerns whole words only: a word whose own spelling is corrupted still counts as a distortion, even when the corruption is severe enough that the word merges into its neighbour or nearly disappears ("ack Order" <- "Pack Order", "PackO rder" <- "Pack Order").

### Input
A JSON list of activity label strings (one cluster).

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
Activity label cluster:
{DISTORTED_STEP3_INPUT}

### Steps
1. Group labels that are the same activity up to character-level typos.
2. In each group, choose the canonical = the correctly-spelled form; the rest are its distorted variants.
3. Keep a group ONLY if it has a canonical AND at least one distorted variant; drop incomplete groups.

### Output
Return ONLY the JSON object: { "response": { "<canonical>": ["<distorted>", ...], ... } }, using labels copied EXACTLY from the input. If none qualify, return { "response": {} }.
"""


# ==========================================================================
# 정합화: LLM 매핑을 입력 클러스터에 맞춰 정리 (canonical+distorted 둘 다 있어야 유지)
# ==========================================================================
def _reconcile3(mapping, labels):
    """LLM 매핑을 입력 클러스터 라벨에 맞춰 정리:
       - canonical / distorted 모두 클러스터에 실재해야 함 (환각 제거)
       - distorted 는 canonical 과 다르고, 다른 canonical 키가 아니며, 중복 배정 안 됨
       - distorted 가 하나도 안 남은 canonical 은 드롭 (canonical 만 있고 distorted 없음 → 제외)
       반환: {canonical: [distorted, ...]}"""
    if not isinstance(mapping, dict):
        return {}
    valid = set(labels)
    canons = [c for c in mapping if c in valid]        # 클러스터에 실재하는 canonical 만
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
        if kept:                                        # canonical + distorted≥1 둘 다 있을 때만
            out[canon] = kept
    return out


# ==========================================================================
# Run: 각 클러스터에서 canonical ↔ distorted 매핑 추출 → 전체 병합
# ==========================================================================
def run_step3(llm, model_, res_s2):
    """res_s2 (step2 클러스터 리스트, list[list[str]])의 각 클러스터에서
       canonical↔distorted 매핑을 LLM 으로 추출.
       canonical 만 있거나 distorted 만 있는 라벨은 제외.
       반환: {canonical: [distorted, ...]} — 모든 클러스터 결과 병합."""
    print(">>> Running Step 3 (canonical ↔ distorted mapping)")
    result_map = {}
    for cluster in tqdm(res_s2, desc="Step 3"):
        labels = list(dict.fromkeys(cluster))           # 순서 유지 중복 제거
        if len(labels) < 2:                             # canonical+distorted 쌍 불가
            continue
        user_prompt = USER_PROMPT_DISTORTED_STEP3.replace(
            "{DISTORTED_STEP3_INPUT}", json.dumps(labels, ensure_ascii=False, indent=2))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_DISTORTED_STEP3},
                  {"role": "user", "content": user_prompt}]
        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        mapping = _reconcile3(result.get('response', {}), labels)
        for canon, dists in mapping.items():            # 클러스터 간 병합 (같은 canonical 이면 합침)
            cur = result_map.setdefault(canon, [])
            for d in dists:
                if d not in cur:
                    cur.append(d)
    print(f"    - canonical labels with distortions: {len(result_map)}")
    return result_map
