import json
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Step 5
#   Phase A (LLM): 각 key 가 진짜 canonical 인지 확인. 진짜 canonical 이 value 쪽에 있으면
#                  그 값을 key 로 올리고 옛 key 는 value 로 내림 (key/value swap).
#   Phase B (code): case mutation 보정 — "로그 최다 빈도 형태 = canonical" 가정으로
#                   key 와 (key 의 대소문자 변형인 value)들의 빈도를 비교해 최다를 key 로.
# ==========================================================================
SYSTEM_PROMPT_DISTORTED_STEP5 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given a group of activity labels that are all character-level variants (typos / OCR corruptions) of ONE underlying activity: a currently-assumed CANONICAL label plus its distorted variants. Decide which label in the group is the TRUE canonical — the correctly-spelled, well-formed form — because the currently-assumed canonical might ITSELF be a distortion.

### Key Concepts
- **Canonical form**: the correctly-spelled, well-formed version of the activity label (correct characters, standard capitalization, correct spacing). Exactly one label in the group is the intended correct spelling; the rest are its typo / OCR corruptions.
- All labels in the group denote the SAME activity — they differ only by character-level corruption, never by a real word.

### Input
- The currently-assumed canonical label.
- Its distorted variants.

### How to Decide
- Among ALL the labels (the assumed canonical AND the variants), pick the ONE that is the correctly-spelled, well-formed canonical form.
- It may be the currently-assumed canonical, OR it may be one of the variants (if the assumed canonical is itself misspelled).
  - **Anti-Acronym Bias**: do NOT assume an ALL-CAPS label is a valid acronym; it can itself be a distortion.

### Constraints
- Return EXACTLY ONE label, copied EXACTLY, chosen from the provided labels (the assumed canonical or one of the variants). Never invent a label.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{ "response": "the true canonical label" }
"""

USER_PROMPT_DISTORTED_STEP5 = """
### Task
From the labels below (a currently-assumed canonical and its distorted variants — all the SAME activity, differing only by typos), pick the ONE that is the true correctly-spelled canonical form.

### Input Data
- Currently-assumed canonical: "{KEY}"
- Distorted variants: {VALUES}

### Output
Return ONLY the JSON object: { "response": "<the true canonical label>" }, copied EXACTLY from the provided labels (the assumed canonical or one of the variants).
"""


def run_step5(llm, model_, res_s4, act_col='activity'):
    """Phase A(LLM canonical 검증 + swap)만 수행: 진짜 canonical(정확 철자 + 표준 대소문자)을
       LLM 이 골라 key 로 확정한다. case mutation 도 LLM 판단에 맡김(빈도 기반 Phase B 제거).
       current_df/act_col 는 더 이상 사용하지 않지만 호출 호환을 위해 남겨둠.
       반환: 업데이트된 {canonical: [distorted, ...]} (원본 res_s4 는 보존)."""
    print(">>> Running Step 5 (LLM canonical check only)")
    corrected = {}
    llm_swapped = 0
    for key, values in tqdm(res_s4.items(), desc="Step 5"):
        values = list(values)
        if values:
            user_prompt = (USER_PROMPT_DISTORTED_STEP5
                           .replace("{KEY}", str(key))
                           .replace("{VALUES}", json.dumps(values, ensure_ascii=False)))
            prompt = [{"role": "system", "content": SYSTEM_PROMPT_DISTORTED_STEP5},
                      {"role": "user", "content": user_prompt}]
            res = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            canon = res.get('response')
            if isinstance(canon, str) and canon in values and canon != key:   # 진짜 canonical 이 value 에 있음
                values = [v for v in values if v != canon] + [key]            # 옛 key 를 value 로
                key = canon                                                   # value 였던 걸 key 로 승격
                llm_swapped += 1
        cur = corrected.setdefault(key, [])                                   # key 충돌 시 union
        for v in values:
            if v != key and v not in cur:
                cur.append(v)
    print(f"    - LLM canonical swaps: {llm_swapped},  canonical labels: {len(corrected)}")
    return corrected
