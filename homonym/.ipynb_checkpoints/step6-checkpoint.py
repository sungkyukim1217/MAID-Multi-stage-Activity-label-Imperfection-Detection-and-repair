import json
from collections import defaultdict, Counter
from util import llm_gen   # step3/6와 동일한 호출 유틸
from tqdm import tqdm


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_STEP6 = """### Role
You are a Process Mining Data Analyst. You are given a HOMONYM activity (one label that may merge several distinct real-world activities) and a list of CANDIDATE original activities that were structurally/statistically matched as its possible constituents. Your job is precision cleanup: for each candidate, weigh the evidence that it belongs to the homonym against the evidence that it does not, and decide even-handedly. Remove a candidate when its removal-side is clearly stronger than its keep-side; keep it when its keep-side is stronger. Do not remove a candidate merely for being the weakest of the set. If every candidate belongs, return None.

### Key Concepts
- Homonym: a single activity label that lumps together several distinct activities under one name.
- Candidate (original): an activity that may be one of the true constituents merged into the homonym.
- BELONGS: the candidate plausibly plays the same process role as the homonym - it sits in the same directly-follows context AND behaves like an alternative/constituent of the homonym across cases.
- DOES NOT BELONG: the candidate was grouped only by coincidental context overlap - a different kind of activity, or one that merely co-occurs alongside the homonym rather than standing in for it.

### Input
A JSON object describing one homonym and its candidate list:
- `homonym`, `homonym_frequency`, `homonym_top_contexts`: the homonym and its most frequent (pred, succ) contexts with share `pct`.
- `current_total_covered`: how much of the homonym's context (by pct) the WHOLE candidate set explains together.
- `n_total_cases`: total number of cases in the log.
- `candidates`: each candidate has
  - `activity`, `frequency`
  - `shared_context_pairs`: number of (pred, succ) pairs shared with the homonym.
  - `homonym_covered_pct`: how much of the HOMONYM's context this candidate alone covers (gross).
  - `candidate_covered_pct`: how much of THIS candidate's own occurrences sit in the homonym's context (low = the candidate mostly lives elsewhere -> weakly related).
  - `top_contexts`: the candidate's own most frequent (pred, succ) contexts.
  - `total_covered_without_this`, `coverage_drop_if_removed`: set coverage without this candidate, and the unique coverage lost by removing only it (very low = its coverage is fully duplicated by other candidates).
  - `case_stats`: within cases that contain the homonym OR this candidate - `union_pct_of_all_cases`, and the split `key_only_pct` (homonym without candidate) / `both_pct` (both together) / `value_only_pct` (candidate without homonym).
- `previously_removed` (may be absent): candidates already removed in earlier rounds of THIS cleanup, each shown with the exact fields it had at the moment it was removed. Use it only as a reference for a consistent decision - a remaining candidate that looks similar to or weaker than these is likely also a removal, while one clearly stronger than all of them should be kept.

### How to Decide
Judge holistically, weighing the signals below together. Assess each candidate ON ITS OWN by weighing its keep-side against its removal-side even-handedly - presume each candidate belongs unless there is clear, strong evidence against it. Remove a candidate when its removal-side is clearly stronger than its keep-side; keep it when its keep-side is stronger. Do not remove a candidate merely for being the weakest of the set. If every candidate belongs, return None.

A candidate BELONGS (keep it) when:
- Strong context tie: high `candidate_covered_pct`, meaningful `homonym_covered_pct`, several `shared_context_pairs`, or `top_contexts` that resemble the homonym's contexts.
- Distinctive coverage: its `coverage_drop_if_removed` is not low - it covers part of the homonym that other candidates do not.
- Alternative-like behavior: its `value_only_pct` is not low - it appears on its own, without the homonym, in a fair share of cases, like a genuine constituent.
- Semantic fit: the activity name is the same type of action or subject as the homonym, or a plausible sub-type or variant of it.

A candidate is a REMOVAL candidate when:
- Weak context tie: low `candidate_covered_pct`, low `homonym_covered_pct`, few `shared_context_pairs`, or `top_contexts` that do not resemble the homonym's contexts.
- Redundant AND weak: low `coverage_drop_if_removed` means removing it loses almost nothing - a reason to drop it only if it is ALSO weakly tied. Do not drop a strongly-tied, high-coverage candidate merely because its coverage overlaps others.
- Co-occurrence pattern: its `both_pct` is high while its `value_only_pct` is low - it almost always appears TOGETHER with the homonym and rarely on its own - more likely a companion activity that was incidentally grouped.
- Semantic mismatch: the activity name is clearly a different type of action or subject than the homonym.

Remove only when SEVERAL removal signals hold together AND no keep-signal is strong; a single weak signal is not enough.
For each candidate, weigh its own keep-side against its own removal-side. Nominate a candidate when its removal-side is clearly stronger than its keep-side. If every candidate's keep-side is stronger than its removal-side, return None. If `previously_removed` is present, use it as a reference for consistency, but still decide each remaining candidate on its own keep-side versus removal-side. 

### Constraints
- Return exactly ONE activity name taken verbatim from `candidates`, or None.
- Never invent an activity that is not in `candidates`.
- Return at most one candidate - the single most-suspicious one - or None.
- Do not remove a candidate merely for being the weakest of the set; base the decision on its own keep-side versus removal-side.
- Output JSON only. No explanation.

### Output Format
{"response": "<activity to remove>"}   -> exactly one candidate activity
{"response": null}                     -> nothing should be removed
"""

USER_PROMPT_STEP6 = """### Task
Given one homonym and its candidate list, weigh each candidate's keep-side against its removal-side even-handedly. Remove a candidate when its removal-side is clearly stronger than its keep-side; if every candidate's keep-side is stronger, return null. Do not remove a candidate merely for being the weakest of the set.

### Input Data
{STEP6_INPUT}

### Steps
1. Read `homonym_top_contexts` to understand the homonym's process role.
2. For each candidate, weigh its keep-side (strong context tie, distinctive coverage, alternative-like case behavior, semantic fit) against its removal-side (weak or redundant tie, always co-occurring, semantic mismatch).
3. Assess each candidate on its own by weighing its keep-side against its removal-side even-handedly.
4. Return the candidate whose removal-side is clearly stronger than its keep-side (the single strongest such case if several qualify); if every candidate's keep-side is stronger, return null.

### Output
{"response": "<one activity>"} or {"response": null}
"""


# ==========================================================================
# Context / coverage helpers
# ==========================================================================
def get_flow(df, target_list=None, case_col='case_id', time_col='timestamp', act_col='activity'):
    df_sorted = df.sort_values([case_col, time_col])
    pair_counter = defaultdict(Counter)
    for cid, grp in df_sorted.groupby(case_col):
        acts = grp[act_col].tolist()
        for i, a in enumerate(acts):
            pred = acts[i-1] if i > 0 else 'START'
            succ = acts[i+1] if i < len(acts)-1 else 'END'
            pair_counter[a][(pred, succ)] += 1
    target_set = set(target_list) if target_list is not None else None
    flow_data = {}
    for act in sorted(df[act_col].unique()):
        if target_set is not None and act not in target_set:
            continue
        pairs = pair_counter[act]
        total = sum(pairs.values())
        if not total:
            flow_data[act] = {}
            continue
        kept = {}
        for (pred, succ), f in pairs.most_common():
            kept[(pred, succ)] = {'frequency': f, 'pct': round(f / total * 100, 1)}
        flow_data[act] = kept
    return flow_data

def compare_weighted(homo_ctx, org_ctx):
    """homo와 org가 공유하는 (pred,succ)가 각자의 context에서 차지하는 pct 합."""
    shared = set(homo_ctx) & set(org_ctx)
    return {'shared': len(shared),
            'homo_covered_pct': round(sum(homo_ctx[k]['pct'] for k in shared), 1),
            'org_covered_pct':  round(sum(org_ctx[k]['pct'] for k in shared), 1)}


def total_covered(key_pairs_pct, members, flow_data):
    """members가 덮는 (pred,succ) 합집합의 homonym pct 합 (step4와 동일)."""
    covered = set()
    for m in members:
        if m in flow_data:
            covered |= (set(flow_data[m]) & set(key_pairs_pct))
    return sum(key_pairs_pct[p] for p in covered)


def case_stats(key, v, case_acts, all_cases, n_total):
    """step5 관점: key 또는 v 가 든 케이스만 추출해 분포 계산."""
    union = [c for c in all_cases if key in case_acts[c] or v in case_acts[c]]
    n_union = len(union)
    if not n_union:
        return {"n_union_cases": 0, "union_pct_of_all_cases": 0.0,
                "key_only_pct": 0.0, "both_pct": 0.0, "value_only_pct": 0.0}
    key_only = sum(1 for c in union if key in case_acts[c] and v not in case_acts[c])
    both     = sum(1 for c in union if key in case_acts[c] and v in case_acts[c])
    val_only = sum(1 for c in union if key not in case_acts[c] and v in case_acts[c])
    return {
        "n_union_cases": n_union,
        "union_pct_of_all_cases": round(n_union / n_total * 100, 1),  # (key or v) 케이스 / 전체
        "key_only_pct":   round(key_only / n_union * 100, 1),         # union 중 key만
        "both_pct":       round(both     / n_union * 100, 1),         # union 중 key & value
        "value_only_pct": round(val_only / n_union * 100, 1),         # union 중 value만
    }


def build_key_payload(key, values, flow, case_acts, all_cases, n_total,
                      min_ctx, max_ctx, pct_floor, previously_removed=None):
    """key 하나에 대한 LLM 입력 payload(dict). step2/4/5 정보를 모두 담는다."""
    total_freq = lambda ctx: sum(i['frequency'] for i in ctx.values())

    def contexts(ctx):
        ranked = sorted(ctx.items(), key=lambda x: -x[1]['pct'])
        kept = ranked[:min_ctx]                      # 최소 min_ctx개는 무조건
        for item in ranked[min_ctx:max_ctx]:         # (min_ctx+1)~max_ctx번째: pct_floor 초과만
            if item[1]['pct'] > pct_floor:
                kept.append(item)
            else:
                break                                # 정렬돼있어 이후는 전부 이하
        return [{"pred": p, "succ": s, "pct": info['pct'], "freq": info['frequency']}
                for (p, s), info in kept]

    k_ctx = flow.get(key, {})
    key_pairs_pct = {p: info['pct'] for p, info in k_ctx.items()}
    members = [v for v in values if v in flow]
    base_total = total_covered(key_pairs_pct, members, flow)   # step4: 현재 전체 union coverage

    cands = []
    for v in values:
        v_ctx = flow.get(v, {})
        m = compare_weighted(k_ctx, v_ctx)
        without = [x for x in members if x != v]
        tc_without = total_covered(key_pairs_pct, without, flow)
        cands.append({
            "activity": v,
            "frequency": total_freq(v_ctx),
            # --- step2/6: 문맥 공유 ---
            "shared_context_pairs": m['shared'],
            "homonym_covered_pct": m['homo_covered_pct'],
            "candidate_covered_pct": m['org_covered_pct'],
            "top_contexts": contexts(v_ctx),
            # --- step4: coverage 기여 ---
            "total_covered_without_this": round(tc_without, 1),
            "coverage_drop_if_removed": round(base_total - tc_without, 1),
            # --- step5: 케이스 동시출현 ---
            "case_stats": case_stats(key, v, case_acts, all_cases, n_total),
        })
    cands.sort(key=lambda c: -c['candidate_covered_pct'])
    out = {
        "homonym": key,
        "homonym_frequency": total_freq(k_ctx),
        "homonym_top_contexts": contexts(k_ctx),
        "current_total_covered": round(base_total, 1),
        "n_total_cases": n_total,
    }
    if previously_removed:
        out["previously_removed"] = previously_removed   # 이미 제거된 후보들의 '제거 시점' 정보
    out["candidates"] = cands
    return out


# ==========================================================================
# Run: 한 번에 하나씩 제거하는 반복 루프 (LLM None or 후보 1개 남을 때까지)
# ==========================================================================
def _parse_victim(result, current):
    """LLM 응답에서 제거 대상 1개를 뽑는다. 없거나 유효하지 않으면 None."""
    victim = result.get('response') if isinstance(result, dict) else None
    if isinstance(victim, list):
        victim = victim[0] if victim else None
    if isinstance(victim, str) and victim.strip().lower() in ('none', 'null', ''):
        victim = None
    if victim not in current:            # None 이거나 목록에 없는 값이면 종료 신호
        return None
    return victim


def run_step6(llm, model_, llm_repetition, current_df, step5_output, act_list,
              min_ctx=5, max_ctx=10, pct_floor=2.5,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    print(">>> Running Step 6 (iterative LLM pruning)")
    df = current_df[current_df[act_col].isin(act_list)]
    need = set(step5_output) | {v for vs in step5_output.values() for v in vs}
    flow = get_flow(df, target_list=need, case_col=case_col, time_col=time_col, act_col=act_col)

    # step5 관점 case membership 은 원본 current_df 기준 (step5 와 동일 의미)
    case_acts = current_df.groupby(case_col)[act_col].agg(set)
    all_cases = list(case_acts.index)
    n_total = len(all_cases)

    step6_output = {}
    for homo_act, candidates in tqdm(step5_output.items(), desc="Step 6"):
        current = list(candidates)
        removed_info = []      # 제거된 후보들의 '제거 시점' 정보 스냅샷 (다음 라운드 payload 에 참고용으로 전달)
        # 후보 1개 남거나 LLM 이 None 줄 때까지 한 개씩 제거
        while len(current) > 1:
            payload = build_key_payload(homo_act, current, flow, case_acts, all_cases, n_total,
                                        min_ctx=min_ctx, max_ctx=max_ctx, pct_floor=pct_floor,
                                        previously_removed=removed_info)
            user_prompt = USER_PROMPT_STEP6.replace(
                "{STEP6_INPUT}", json.dumps(payload, ensure_ascii=False))
            prompt = [{"role": "system", "content": SYSTEM_PROMPT_STEP6},
                      {"role": "user", "content": user_prompt}]

            result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            victim = _parse_victim(result, current)
            if victim is None:            # 더 지울 것 없음
                break
            # victim 의 '이번 payload 시점' 정보를 스냅샷으로 기록 -> 다음 라운드 payload 에 포함
            victim_info = next((c for c in payload["candidates"] if c["activity"] == victim), None)
            if victim_info is not None:
                removed_info.append(victim_info)
            current.remove(victim)

        if len(current) > 1:              # value 1개 이하 key 는 제외 (기존 convention)
            step6_output[homo_act] = current

    print(f"    - remaining homonyms: {len(step6_output)}")
    return step6_output
