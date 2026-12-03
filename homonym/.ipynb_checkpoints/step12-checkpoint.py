import json
import numpy as np
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_STEP12 = """
### Role
You are a Process Mining Data Analyst. A HOMONYM is one activity label that has been used for SEVERAL distinct real-world activities, so every occurrence of it hides which activity actually happened. You are given one case to repair, the homonym label, the list of its original (specific) activities, and a set of reference cases from the same log. Decide, for EACH occurrence of the homonym in the case to repair, which original activity it stands for.

### Key Concepts
- **Homonym**: an over-broad label covering several distinct activities; the same string appears at different points of a process for different real activities.
- **Original activities**: the specific activities the homonym merges. Exactly one of them is what actually happened at each occurrence.
- **Position decides**: which original an occurrence stands for is determined by WHERE it sits — the activities before and after it inside its case, and how far along the case it appears. The same homonym string may map to a DIFFERENT original at each of its occurrences within one case.
- **Reference cases**: other cases of the same process, shown to reveal the normal ordering — where each original activity usually appears, and which steps surround it. Some reference cases contain the originals themselves; use them to learn the position each original occupies.

### Input
- The homonym label and its original activities.
- Reference cases from the log, each a time-ordered list of events.
- The case to repair, a time-ordered list of events; the occurrences to resolve are the events whose activity is the homonym.

### How to Decide
1. From the reference cases, learn where each original activity normally sits — what precedes it, what follows it, at which stage of the case it occurs.
2. In the case to repair, take each occurrence of the homonym one at a time and read its surrounding events.
3. Assign the original activity whose learned position best matches that occurrence.
4. Resolve every occurrence, even when the evidence is weak: choose the most plausible original rather than leaving it unassigned.

### Constraints
- Assign an original activity to EVERY event whose activity is the homonym, and to no other event.
- Use event ids exactly as given, and choose activities ONLY from the listed original activities, copied EXACTLY.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" mapping each homonym event id to the original activity it stands for:
{ "response": {"<event_id>": "<original activity>", "<event_id>": "<original activity>"} }
"""

USER_PROMPT_STEP12 = """
### Task
In the case to repair below, decide for each occurrence of the homonym which of its original activities actually happened, using the reference cases to learn where each original normally sits.

### Input Data
- Homonym label: "{HOMONYM}"
- Its original activities: {ORIGINALS}
- Reference cases (time-ordered):
{REFERENCE_CASES}
- Case to repair (time-ordered; resolve the events marked with the homonym label):
{TARGET_CASE}
- Event ids to resolve: {TARGET_IDS}

### Steps
1. Read the reference cases and note the usual position of each original activity — what comes before it and after it.
2. For each event id to resolve, read its neighbours in the case to repair.
3. Pick the original activity whose usual position best matches that occurrence.

### Output
Return ONLY the JSON object: { "response": {"<event_id>": "<original activity>", ...} }, covering every event id to resolve, using activities copied EXACTLY from the original list.
"""


# ==========================================================================
# 케이스 직렬화 / 유사 케이스 선택
# ==========================================================================
def _case_events(g, act_col, id_col):
    """케이스 그룹 → [{'event_id':..., 'activity':...}, ...] (시간순)."""
    return [{'event_id': str(e), 'activity': str(a)}
            for e, a in zip(g[id_col], g[act_col])]


def _fmt_cases(cases):
    """케이스 리스트를 토큰 절약형 JSON 라인으로 (케이스당 한 줄)."""
    return "\n".join(json.dumps(c, ensure_ascii=False) for c in cases)


def _jaccard(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _pick_reference_cases(target_acts, pool, k=10):
    """target_acts(set)와 activity 집합 Jaccard 유사도가 높은 케이스 k개 선택.
       pool: {cid: (activity set, events)}"""
    scored = sorted(((_jaccard(target_acts, s), cid) for cid, (s, _) in pool.items()),
                    key=lambda x: (-x[0], x[1]))
    return [cid for _, cid in scored[:k]]


# ==========================================================================
# Run: homonym 별 → 그 homonym 이 등장하는 케이스별 → LLM 으로 original 배정
# ==========================================================================
def run_step12(llm, model_, current_df, res_s11, n_ref=10,
               case_col='case_id', time_col='timestamp', act_col='activity',
               id_col='event_id'):
    """res_s11 ({homonym: [original activities]})의 각 homonym 에 대해,
       그 homonym 을 포함한 케이스를 하나씩 LLM 에 주고 각 occurrence 를 original 로 배정.
       참조 케이스: homonym+originals 중 2개 이상을 포함한 케이스 중, 대상 케이스와
       activity 집합이 가장 비슷한 n_ref 개.
       반환: {event_id: original activity} — 치환용 매핑."""
    print(">>> Running Step 12 (per-case homonym resolution)")
    d = current_df.sort_values([case_col, time_col])
    groups = {cid: g for cid, g in d.groupby(case_col, sort=False)}
    case_acts = {cid: set(g[act_col].astype(str)) for cid, g in groups.items()}

    fix_map = {}
    for H, originals in tqdm(res_s11.items(), desc="Step 12"):
        originals = [str(o) for o in originals]
        family = set(originals) | {str(H)}
        # 참조 후보: family 중 2개 이상 포함한 케이스 (homonym 자체만 있는 케이스는 정보가 없음)
        pool = {cid: (acts, groups[cid]) for cid, acts in case_acts.items()
                if len(acts & family) >= 2}
        target_cids = [cid for cid, acts in case_acts.items() if str(H) in acts]

        for cid in target_cids:
            g = groups[cid]
            events = _case_events(g, act_col, id_col)
            target_ids = [e['event_id'] for e in events if e['activity'] == str(H)]
            if not target_ids:
                continue
            t_acts = case_acts[cid] | family                     # 케이스 activity + homonym/originals
            ref_pool = {c: v for c, v in pool.items() if c != cid}
            ref_cids = _pick_reference_cases(t_acts, ref_pool, k=n_ref)
            ref_block = "\n".join(
                f"- case {c}: {_fmt_cases([_case_events(groups[c], act_col, id_col)])}"
                for c in ref_cids) or "  (none)"

            user_prompt = (USER_PROMPT_STEP12
                           .replace("{HOMONYM}", str(H))
                           .replace("{ORIGINALS}", json.dumps(originals, ensure_ascii=False))
                           .replace("{REFERENCE_CASES}", ref_block)
                           .replace("{TARGET_CASE}", json.dumps(events, ensure_ascii=False))
                           .replace("{TARGET_IDS}", json.dumps(target_ids, ensure_ascii=False)))
            prompt = [{"role": "system", "content": SYSTEM_PROMPT_STEP12},
                      {"role": "user", "content": user_prompt}]
            res = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            resp = res.get('response', {})
            if not isinstance(resp, dict):
                continue
            valid_ids, valid_acts = set(target_ids), set(originals)
            for eid, act in resp.items():                        # 환각 제거
                if str(eid) in valid_ids and str(act) in valid_acts:
                    fix_map[str(eid)] = str(act)

    print(f"    - resolved homonym events: {len(fix_map)}")
    return fix_map


# ==========================================================================
# 적용: {event_id: original} 을 activity 에 반영
# ==========================================================================
def apply_step12(current_df, fix_map, act_col='activity', id_col='event_id'):
    """fix_map({event_id: original})을 적용한 새 df 반환 (원본 보존)."""
    out = current_df.copy()
    ids = out[id_col].astype(str)
    out[act_col] = [fix_map.get(i, a) for i, a in zip(ids, out[act_col].astype(str))]
    n = int((out[act_col].values != current_df[act_col].astype(str).values).sum())
    print(f"    - fixed events: {n}")
    return out
