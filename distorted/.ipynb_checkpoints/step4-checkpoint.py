import math
import json
from tqdm import tqdm
from rapidfuzz.distance import DamerauLevenshtein as DL
from util import llm_gen

BASE = 1.5                                          # step1과 동일한 편집거리 budget base


# ==========================================================================
# 편집거리(step1 규칙)로 canonical 의 미매칭 오탈자 후보 수집
# ==========================================================================
def _budget(a, b, base=BASE):
    return max(1, round(math.log(max(len(a), len(b), 1), base)))


def _edit_candidates(canon, acts, base=BASE):
    """로그 activity 중 canon 과 편집거리(step1 규칙) 이내인 것 (canon 자기 자신 제외)."""
    out = []
    for a in acts:
        if a == canon:
            continue
        bud = _budget(canon, a, base)
        if DL.distance(canon, a, score_cutoff=bud) <= bud:
            out.append(a)
    return out


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_DISTORTED_STEP4 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE canonical (correctly-spelled) activity label, the distorted variants already matched to it, and a list of CANDIDATE labels that are within a small edit distance of the canonical but NOT yet matched. Decide which candidates are genuine DISTORTIONS (typo / OCR corruptions) of THIS canonical, and return only those.

### Key Concepts
- **Canonical form**: the correctly-spelled activity label.
- **Distorted label**: a character-level corruption (typo / OCR fault) of the canonical — the SAME word(s), only misspelled. Corruption types (one OR MORE may co-occur): case mutation, character omission, insertion, transposition, or substitution (QWERTY-neighbor / visually-similar). A distortion never changes the actual words, only their spelling.
- The already-matched distortions are shown as reference for what "a distortion of this canonical" looks like.
- **Synonymous Labels (Semantic Equivalence) — NOT a distortion**: a candidate naming the SAME activity with DIFFERENT wording — an equivalent term, different word order, or an abbreviation / paraphrase ("Close Ticket" vs "Mark Issue Resolved") — is a different imperfection pattern. So is the canonical plus a real qualifier that changes scope or urgency ("Restart server" vs "Restart server - emergency"). REJECT such candidates.
- **Polluted Labels (Mutable Qualifiers) — NOT a distortion**: a candidate that is the canonical plus instance-specific noise — IDs, codes, timestamps, or resource names, usually next to a delimiter ("Assign ticket" vs "Assign ticket#4471-agent12"). The extra text is appended data, not a corrupted character. REJECT such candidates.
- **Word-level differences**: a distortion corrupts the spelling of a word; it does not add, drop, or replace a whole word. If one label has a word the other lacks, or a word is replaced by a different word (including a different form of the same word), the two are different activities even when their edit distance is small — "Pack Order" vs "Pack Partial Order" (an added word), "Pack Order" vs "Packing Order" (a different word form), "Verify Stock" vs "Verify Batch" (a different word). This concerns whole words only: a word whose own spelling is corrupted still counts as a distortion, even when the corruption is severe enough that the word merges into its neighbour or nearly disappears ("ack Order" <- "Pack Order", "PackO rder" <- "Pack Order").

### Input
- The canonical label.
- Its already-matched distorted variants (reference).
- Candidate labels (close to the canonical by edit distance) to judge.

### How to Decide
- Keep a candidate if it is a plausible character-level distortion of the canonical: mentally correcting its typos yields the SAME words as the canonical.
- Reject a candidate if it is actually a DIFFERENT activity (differs by a real word / different meaning), only coincidentally similar in spelling, or a distortion of some OTHER label rather than this canonical.

### Constraints
- Choose ONLY from the given candidate list, copied EXACTLY. Never invent labels; never return the canonical itself or an already-matched variant.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{ "response": ["selected distorted 1", "selected distorted 2"] }
If none qualify, return { "response": [] }.
"""

USER_PROMPT_DISTORTED_STEP4 = """
### Task
From the candidate labels below, select those that are genuine character-level DISTORTIONS (typos / OCR faults) of the given canonical activity. Reject candidates that are actually different activities or only coincidentally similar in spelling.

### Input Data
- Canonical form: "{CANONICAL}"
- Already-matched distorted variants: {MATCHED}
- Candidate labels to judge (near by edit distance, not yet matched): {CANDIDATES}

### Steps
1. Read the canonical and its already-matched variants to see what a distortion of THIS canonical looks like.
2. For each candidate, mentally correct its typos: if it collapses to the SAME words as the canonical, it is a distortion.
3. Reject candidates that are a different activity, a synonym or qualified variant, a polluted variant (canonical + instance noise), or a distortion of some OTHER label.

### Output
Return ONLY the JSON object: { "response": ["<selected distorted>", ...] } using labels copied EXACTLY from the candidate list. If none qualify, return { "response": [] }.
"""


# ==========================================================================
# Run: canonical 별 편집거리 미매칭 후보 → LLM 검증 → 해당 key 에 추가
# ==========================================================================
def run_step4(llm, model_, res_s3, current_df, act_col='activity', base=BASE):
    """res_s3 ({canonical: [distorted, ...]})의 각 canonical에 대해:
       로그에서 편집거리(step1 규칙) 후보 중 아직 매칭 안 된 것(missed)을 뽑아,
       LLM으로 진짜 이 canonical의 distortion인 것만 골라 해당 key에 추가.
       반환: 업데이트된 {canonical: [distorted, ...]} (원본 res_s3 는 보존)."""
    print(">>> Running Step 4 (edit-distance recall + LLM validation)")
    acts = current_df[act_col].astype(str).unique().tolist()
    updated = {k: list(v) for k, v in res_s3.items()}       # 원본 보존 (리스트까지 복사)
    added_total = 0
    for canon in tqdm(list(updated.keys()), desc="Step 4"):
        matched = updated[canon]
        matched_set = set(matched)
        missed = [a for a in _edit_candidates(canon, acts, base) if a not in matched_set]
        if not missed:                                      # 추가 후보 없으면 스킵 (토큰 절약)
            continue
        user_prompt = (USER_PROMPT_DISTORTED_STEP4
                       .replace("{CANONICAL}", str(canon))
                       .replace("{MATCHED}", json.dumps(matched, ensure_ascii=False))
                       .replace("{CANDIDATES}", json.dumps(missed, ensure_ascii=False)))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_DISTORTED_STEP4},
                  {"role": "user", "content": user_prompt}]
        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        resp = result.get('response', [])
        if not isinstance(resp, list):
            continue
        miss_set = set(missed)
        for s in resp:                                      # missed 에 실재 + 중복 아님만 추가
            if s in miss_set and s not in matched_set and s != canon:
                matched.append(s); matched_set.add(s); added_total += 1
    print(f"    - newly added distortions: {added_total}")
    return updated
